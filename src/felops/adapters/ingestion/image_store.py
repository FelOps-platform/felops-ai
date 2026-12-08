"""Interim local filesystem ImageStore adapter for extracted PDF images.

V1 stores extracted images on local disk/volume scoped by ``workspace_id`` and
``source_id``. Production deployments are expected to swap this adapter behind
the :class:`felops.ports.ingestion.ImageStore` port for object storage (such as
cloud S3 or self-hosted MinIO) or Postgres.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from urllib.parse import quote

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_SEGMENT_BYTES = 200
_TRUNCATED_PREFIX_BYTES = 180
_MIME_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}


def _harden_segment(encoded: str, raw: str) -> str:
    """Bound segment length to NAME_MAX and avoid case-insensitive FS collisions."""
    if len(encoded) > _MAX_SEGMENT_BYTES:
        prefix = encoded[:_TRUNCATED_PREFIX_BYTES]
        if prefix.endswith("%"):
            prefix = prefix[:-1]
        elif len(prefix) >= 2 and prefix[-2] == "%":
            prefix = prefix[:-2]
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{prefix}~{digest}"
    if raw != raw.lower():
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return f"{encoded}~{digest}"
    return encoded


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
    return _harden_segment(quote(cleaned, safe="-._"), cleaned)


def _validate_image_id(value: str) -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or cleaned.startswith(".")
        or not _SAFE_SEGMENT_RE.fullmatch(cleaned)
    ):
        raise ValueError("image_id contains unsafe path characters")
    return _harden_segment(cleaned, cleaned)


def _ensure_expected_paths(
    root: Path,
    ws: str,
    src: str,
    filename: str | None = None,
) -> tuple[Path, Path, Path | None]:
    expected_ws = root / ws
    expected_src = expected_ws / src
    expected_target = expected_src / filename if filename is not None else None
    if expected_ws.is_symlink():
        raise ValueError("Workspace directory must not be a symlink")
    if expected_ws.resolve(strict=False) != expected_ws:
        raise ValueError("Resolved workspace path escapes expected location")
    if expected_src.is_symlink():
        raise ValueError("Source directory must not be a symlink")
    if expected_src.resolve(strict=False) != expected_src:
        raise ValueError("Resolved source path escapes expected location")
    if expected_target is not None:
        if expected_target.is_symlink():
            raise ValueError("Image path must not be a symlink")
        if expected_target.resolve(strict=False) != expected_target:
            raise ValueError("Resolved image path escapes expected location")
    return expected_ws, expected_src, expected_target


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
        ws = _validate_domain_id(workspace_id, "workspace_id")
        src = _validate_domain_id(source_id, "source_id")
        img = _validate_image_id(image_id)
        filename = f"{img}{ext}"

        def _write() -> None:
            expected_ws, expected_src, expected_target = _ensure_expected_paths(
                self._root, ws, src, filename
            )
            assert expected_target is not None
            self._root.mkdir(parents=True, exist_ok=True)
            expected_ws.mkdir(exist_ok=True)
            expected_src.mkdir(exist_ok=True)
            _ensure_expected_paths(self._root, ws, src, filename)

            fd, tmp_name = tempfile.mkstemp(prefix=f".{img}.", suffix=ext, dir=expected_src)
            dir_fd: int | None = None
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                if hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"):
                    dir_fd = os.open(expected_src, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                    if expected_target.is_symlink():
                        raise ValueError("Image path must not be a symlink")
                    os.replace(
                        os.path.basename(tmp_name),
                        filename,
                        src_dir_fd=dir_fd,
                        dst_dir_fd=dir_fd,
                    )
                else:
                    if expected_target.is_symlink():
                        raise ValueError("Image path must not be a symlink")
                    os.replace(tmp_name, expected_target)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
            finally:
                if dir_fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(dir_fd)

        await asyncio.to_thread(_write)
        return f"local:///{ws}/{src}/{filename}"

    async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
        ws = _validate_domain_id(workspace_id, "workspace_id")
        src = _validate_domain_id(source_id, "source_id")

        def _delete() -> int:
            expected_ws, expected_src, _ = _ensure_expected_paths(self._root, ws, src)
            staging = expected_ws / f".deleting.{src}.{uuid.uuid4().hex}"
            try:
                os.rename(expected_src, staging)
            except FileNotFoundError:
                return 0
            try:
                count = sum(
                    1
                    for item in staging.iterdir()
                    if not item.is_symlink() and item.is_file()
                )
            except FileNotFoundError:
                return 0

            def _ignore_missing(_func: object, _path: str, exc: BaseException) -> None:
                if not isinstance(exc, FileNotFoundError):
                    raise exc

            shutil.rmtree(staging, onexc=_ignore_missing)
            return count

        return await asyncio.to_thread(_delete)
