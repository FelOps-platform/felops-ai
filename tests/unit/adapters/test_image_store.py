"""Unit tests for `LocalFileImageStore`."""

from __future__ import annotations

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
    assert key == "local://ws-1/src_abc/p1_img1.png"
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
    assert key_2 == "local://ws-2/src_abc/p1_img1.jpg"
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
    assert (tmp_path / "acme%2Bprod" / "src%401" / "p1_img1.png").read_bytes() == b"plus"
    assert (tmp_path / "acme%252Bprod" / "src%401" / "p1_img1.png").read_bytes() == b"pct"
    assert await store.delete_source(workspace_id="acme+prod", source_id="src@1") == 1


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
