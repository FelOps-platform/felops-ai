"""File-backed `PromptStore` (`prompts/` directory, §5.2).

Layout under the prompts root (the repo's `prompts/` directory):

    prompts/<sub_agent_id>/<name>.md   -> PromptScope.SUB_AGENT
    prompts/platform/<name>.md         -> PromptScope.PLATFORM

Resolution checks the sub-agent template first and falls back to the platform
default (§2.3).

Files are read on every call, so editing a template needs no restart or deploy.
The version is a content hash, so it is stable, changes whenever the text
changes, and can be recorded in run traces.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from felops.ports.prompts import (
    PromptNotFound,
    PromptScope,
    PromptVersion,
)

PLATFORM_DIR = "platform"
TEMPLATE_SUFFIX = ".md"

# Names become path segments, so only plain identifiers are accepted. This
# rejects "../x", absolute paths and separators before any filesystem access.
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _validate_id(value: str, label: str) -> None:
    if not _SAFE_ID.fullmatch(value):
        raise PromptNotFound(f"invalid {label}: {value!r}")


def _candidate_paths(
    root: Path, name: str, sub_agent: str | None
) -> list[tuple[PromptScope, Path]]:
    candidates: list[tuple[PromptScope, Path]] = []
    if sub_agent is not None and sub_agent.casefold() != PLATFORM_DIR:
        candidates.append(
            (
                PromptScope.SUB_AGENT,
                root / sub_agent / f"{name}{TEMPLATE_SUFFIX}",
            )
        )
    candidates.append(
        (PromptScope.PLATFORM, root / PLATFORM_DIR / f"{name}{TEMPLATE_SUFFIX}")
    )
    return candidates


def _read_template(path: Path, root: Path, name: str) -> str | None:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise PromptNotFound(f"prompt path escapes the prompts root: {path!s}")
    if not resolved.is_file():
        return None
    try:
        return resolved.read_bytes().decode("utf-8-sig").replace("\r\n", "\n")
    except (UnicodeDecodeError, OSError) as exc:
        raise PromptNotFound(
            f"prompt template is not valid UTF-8: {name!r}"
        ) from exc


def _build_version(name: str, template: str, scope: PromptScope) -> PromptVersion:
    digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]
    return PromptVersion(
        name=name,
        version="sha256:" + digest,
        template=template,
        scope=scope,
    )


class FilePromptStore:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def resolve(self, name: str, sub_agent_id: str | None = None) -> PromptVersion:
        _validate_id(name, "prompt name")

        if sub_agent_id is not None:
            _validate_id(sub_agent_id, "sub-agent id")

        root = self._root.resolve()
        for scope, path in _candidate_paths(root, name, sub_agent_id):
            template = _read_template(path, root, name)
            if template is not None:
                return _build_version(name, template, scope)
        raise PromptNotFound(
            f"no prompt template named {name!r} for sub-agent {sub_agent_id!r}"
        )
