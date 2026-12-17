"""Unit tests for `LocalFileImageStore`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from felops.adapters.ingestion.image_store import LocalFileImageStore
from felops.ports.ingestion import ImageStore

pytestmark = pytest.mark.asyncio


async def test_image_store_saves_with_workspace_scoping_and_logical_key(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    assert isinstance(store, ImageStore)

    key = await store.save(
        workspace_id="ws-1",
        source_id="src_abc",
        image_id="p1_img1",
        data=b"\x89PNG\r\n\x1a\n",
        mime_type="image/png",
    )
    assert key == "local:///ws-1/src_abc/p1_img1.png"
    assert str(tmp_path) not in key

    saved_file = tmp_path / "ws-1" / "src_abc" / "p1_img1.png"
    assert saved_file.is_file()
    assert saved_file.read_bytes() == b"\x89PNG\r\n\x1a\n"

    # Separate workspace remains isolated.
    key_2 = await store.save(
        workspace_id="ws-2",
        source_id="src_abc",
        image_id="p1_img1",
        data=b"jpeg-bytes",
        mime_type="image/jpeg",
    )
    assert key_2 == "local:///ws-2/src_abc/p1_img1.jpg"
    assert (tmp_path / "ws-2" / "src_abc" / "p1_img1.jpg").read_bytes() == b"jpeg-bytes"


async def test_image_store_delete_source_removes_only_target_source(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    await store.save(workspace_id="ws-1", source_id="src_1", image_id="img1", data=b"a")
    await store.save(workspace_id="ws-1", source_id="src_1", image_id="img2", data=b"b")
    await store.save(workspace_id="ws-1", source_id="src_2", image_id="img1", data=b"c")

    removed = await store.delete_source(workspace_id="ws-1", source_id="src_1")
    assert removed == 2
    assert not (tmp_path / "ws-1" / "src_1").exists()
    assert (tmp_path / "ws-1" / "src_2" / "img1.png").read_bytes() == b"c"
    assert await store.delete_source(workspace_id="ws-1", source_id="src_missing") == 0


async def test_image_store_supports_and_isolates_domain_ids_with_special_chars(
    tmp_path: Path,
) -> None:
    store = LocalFileImageStore(tmp_path)
    key_plus = await store.save(
        workspace_id="acme+prod",
        source_id="src@1",
        image_id="p1_img1",
        data=b"plus",
    )
    key_encoded = await store.save(
        workspace_id="acme%2Bprod",
        source_id="src@1",
        image_id="p1_img1",
        data=b"pct",
    )
    assert key_plus != key_encoded
    assert (tmp_path / key_plus.removeprefix("local:///")).read_bytes() == b"plus"
    assert (tmp_path / key_encoded.removeprefix("local:///")).read_bytes() == b"pct"
    assert "acme%2Bprod/" in key_plus
    assert "acme%252Bprod" in key_encoded
    assert await store.delete_source(workspace_id="acme+prod", source_id="src@1") == 1

    key_lower = await store.save(
        workspace_id="ws-1",
        source_id="src_1",
        image_id="img1",
        data=b"lower",
    )
    key_upper = await store.save(
        workspace_id="WS-1",
        source_id="src_1",
        image_id="img1",
        data=b"upper",
    )
    assert key_lower.lower() != key_upper.lower()
    assert (tmp_path / key_lower.removeprefix("local:///")).read_bytes() == b"lower"
    assert (tmp_path / key_upper.removeprefix("local:///")).read_bytes() == b"upper"


@pytest.mark.parametrize(
    ("workspace_id", "source_id", "image_id"),
    [
        ("../etc", "src_1", "img1"),
        ("ws-1", "..", "img1"),
        ("ws-1", "src_1", "../escape"),
        ("ws/1", "src_1", "img1"),
        ("ws-1", "src:1", "img1"),
        (" ", "src_1", "img1"),
    ],
)
async def test_image_store_rejects_unsafe_path_segments(
    tmp_path: Path, workspace_id: str, source_id: str, image_id: str
) -> None:
    store = LocalFileImageStore(tmp_path)
    with pytest.raises(ValueError):
        await store.save(
            workspace_id=workspace_id,
            source_id=source_id,
            image_id=image_id,
            data=b"bytes",
        )


async def test_image_store_rejects_empty_data_and_unknown_mime(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    with pytest.raises(ValueError):
        await store.save(workspace_id="ws-1", source_id="src_1", image_id="img1", data=b"")
    with pytest.raises(ValueError):
        await store.save(
            workspace_id="ws-1",
            source_id="src_1",
            image_id="img1",
            data=b"abc",
            mime_type="image/gif",
        )


async def test_image_store_blocks_symlinked_workspace_source_and_target_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "keep.txt"
    victim.write_text("important", encoding="utf-8")

    store = LocalFileImageStore(root)
    await store.save(workspace_id="ws-real", source_id="src_real", image_id="img1", data=b"real")

    # 1. Symlinked workspace directory pointing to store root or outside dir.
    root.mkdir(parents=True, exist_ok=True)
    (root / "ws-sym-root").symlink_to(root)
    (root / "ws-sym-other").symlink_to(root / "ws-real")
    for bad_ws in ("ws-sym-root", "ws-sym-other"):
        with pytest.raises(ValueError, match="symlink"):
            await store.save(workspace_id=bad_ws, source_id="src_1", image_id="img1", data=b"x")
        with pytest.raises(ValueError, match="symlink"):
            await store.delete_source(workspace_id=bad_ws, source_id="src_real")
    assert (root / "ws-real" / "src_real" / "img1.png").read_bytes() == b"real"

    # 2. Symlinked source directory pointing to outside or store root.
    (root / "ws-ok").mkdir(parents=True, exist_ok=True)
    (root / "ws-ok" / "src-sym").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        await store.save(workspace_id="ws-ok", source_id="src-sym", image_id="img1", data=b"x")
    with pytest.raises(ValueError, match="symlink"):
        await store.delete_source(workspace_id="ws-ok", source_id="src-sym")
    assert victim.read_text(encoding="utf-8") == "important"

    # 3. Symlinked target image file inside an otherwise valid source dir.
    target_dir = root / "ws-ok" / "src-ok"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "img1.png").symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        await store.save(workspace_id="ws-ok", source_id="src-ok", image_id="img1", data=b"x")
    assert victim.read_text(encoding="utf-8") == "important"


async def test_image_store_concurrent_save_and_delete_is_race_free(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    for round_idx in range(15):
        await store.save(
            workspace_id="ws-1",
            source_id=f"del_{round_idx}",
            image_id="img1",
            data=b"old",
        )

        async def _delete_twice(idx: int = round_idx) -> tuple[int, int]:
            return await asyncio.gather(
                store.delete_source(workspace_id="ws-1", source_id=f"del_{idx}"),
                store.delete_source(workspace_id="ws-1", source_id=f"del_{idx}"),
            )

        results = await asyncio.gather(
            _delete_twice(),
            store.save(
                workspace_id="ws-1",
                source_id=f"keep_{round_idx}",
                image_id="img1",
                data=b"new",
            ),
        )
        counts, saved_key = results
        assert sum(counts) == 1
        assert saved_key == f"local:///ws-1/keep_{round_idx}/img1.png"
        assert (tmp_path / "ws-1" / f"keep_{round_idx}" / "img1.png").read_bytes() == b"new"


async def test_image_store_webp_mime_params_leading_dot_and_long_unicode_ids(
    tmp_path: Path,
) -> None:
    store = LocalFileImageStore(tmp_path)

    webp_key = await store.save(
        workspace_id="ws-1",
        source_id="src_1",
        image_id="p1_img1",
        data=b"RIFFwebp",
        mime_type="image/webp",
    )
    assert webp_key == "local:///ws-1/src_1/p1_img1.webp"

    param_key = await store.save(
        workspace_id="ws-1",
        source_id="src_1",
        image_id="p1_img2",
        data=b"pngbytes",
        mime_type="image/png; charset=binary",
    )
    assert param_key == "local:///ws-1/src_1/p1_img2.png"

    with pytest.raises(ValueError, match="image_id"):
        await store.save(
            workspace_id="ws-1",
            source_id="src_1",
            image_id=".hidden",
            data=b"x",
        )

    long_ws = "مستند-" * 60
    long_src = "مصدر-" * 60
    long_img = "img_" + ("a" * 260)
    long_key = await store.save(
        workspace_id=long_ws,
        source_id=long_src,
        image_id=long_img,
        data=b"long-ok",
    )
    rel_parts = long_key.removeprefix("local:///").split("/")
    assert len(rel_parts) == 3
    assert all(len(part.encode("utf-8")) <= 255 for part in rel_parts)
    assert (tmp_path / Path(*rel_parts)).read_bytes() == b"long-ok"
    assert await store.delete_source(workspace_id=long_ws, source_id=long_src) == 1
