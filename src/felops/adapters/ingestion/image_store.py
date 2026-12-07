"""Interim local filesystem ImageStore adapter for extracted PDF images.

V1 stores extracted images on local disk/volume scoped by ``workspace_id`` and
``source_id``. Production deployments are expected to swap this adapter behind
the :class:`felops.ports.ingestion.ImageStore` port for object storage (such as
cloud S3 or self-hosted MinIO) or Postgres.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MIME_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}


def _validate_domain_id(value: str, field_name: str) -> str:
    """Validate workspace/source IDs matching domain rules and encode safely for paths."""
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned)
    ):
        raise ValueError(f"{field_name} contains unsafe path characters")
    return quote(cleaned, safe="-._")


def _validate_image_id(value: str) -> str:
    cleaned = value.strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_SEGMENT_RE.fullmatch(cleaned):
        raise ValueError("image_id contains unsafe path characters")
    return cleaned


class LocalFileImageStore:
    """Persist and purge extracted ingestion images under a local root directory.

    This is an interim V1 adapter implementing ``ImageStore``. Production
    deployments are expected to replace it with object storage (cloud S3 or
    self-hosted MinIO) or Postgres via config without modifying callers.
    """

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).expanduser().resolve()

    @property
    def root(self) -> Path:
        return self._root

    def _source_dir(self, workspace_id: str, source_id: str) -> tuple[str, str, Path]:
        ws = _validate_domain_id(workspace_id, "workspace_id")
        src = _validate_domain_id(source_id, "source_id")
        candidate = (self._root / ws / src).resolve()
        if not candidate.is_relative_to(self._root):
            raise ValueError("Resolved source path escapes image store root")
        return ws, src, candidate

    async def save(
        self,
        *,
        workspace_id: str,
        source_id: str,
        image_id: str,
        data: bytes,
        mime_type: str = "image/png",
    ) -> str:
        if not data:
            raise ValueError("data must not be empty")
        normalized_mime = mime_type.split(";", 1)[0].strip().lower()
        ext = _MIME_EXTENSIONS.get(normalized_mime)
        if ext is None:
            raise ValueError(f"Unsupported image mime_type: {mime_type}")
        ws, src, source_dir = self._source_dir(workspace_id, source_id)
        img = _validate_image_id(image_id)
        target = (source_dir / f"{img}{ext}").resolve()
        if not target.is_relative_to(source_dir):
            raise ValueError("Resolved image path escapes source directory")

        def _write() -> None:
            source_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{img}.", suffix=ext, dir=source_dir)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(tmp_name, target)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise

        await asyncio.to_thread(_write)
        return f"local://{ws}/{src}/{img}{ext}"

    async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
        _, _, source_dir = self._source_dir(workspace_id, source_id)

        def _delete() -> int:
            if not source_dir.exists():
                return 0
            count = sum(1 for item in source_dir.iterdir() if item.is_file())
            shutil.rmtree(source_dir, ignore_errors=False)
            with contextlib.suppress(OSError):
                source_dir.parent.rmdir()
            return count

        return await asyncio.to_thread(_delete)
