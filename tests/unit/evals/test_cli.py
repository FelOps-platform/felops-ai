"""Offline CLI tests: guardrails, fail-fast errors, cleanup, and output."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from evals.retrieval import cli
from evals.retrieval.runner import load_report, save_report
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.app.settings import Settings
from tests.unit.evals.helpers import make_report, make_slice


def _settings(
    *,
    embedding_url: str | None = "http://tei.local",
    vector_url: str | None = "http://qdrant.local",
) -> Settings:
    return Settings(
        embedding={
            "url": embedding_url,
            "model_id": "BAAI/bge-m3",
            "dim": 1024,
            "batch_size": 32,
            "timeout": 30.0,
            "truncate": True,
        },
        vector={
            "url": vector_url,
            "collection_name": "felops_knowledge",
            "timeout": 10,
        },
    )


class _FakeQdrantClient:
    """Minimal Qdrant surface that records collection lifecycle."""

    instances: list[_FakeQdrantClient] = []
    collisions: set[str] = set()

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.deleted: list[str] = []
        self.closed = False
        self.health_checks = 0
        self.created: set[str] = set()
        self.exists_checks: list[str] = []
        type(self).instances.append(self)

    async def collection_exists(self, name: str) -> bool:
        self.exists_checks.append(name)
        if name == "__felops_eval_health__":
            self.health_checks += 1
            return True
        return name in self.created or name in type(self).collisions

    async def delete_collection(self, name: str) -> None:
        self.deleted.append(name)
        self.created.discard(name)

    async def close(self) -> None:
        self.closed = True


class _UnreachableQdrantClient:
    instances: list[_UnreachableQdrantClient] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.closed = False
        self.delete_calls: list[str] = []
        type(self).instances.append(self)

    async def collection_exists(self, name: str) -> bool:
        raise RuntimeError("qdrant down")

    async def delete_collection(self, name: str) -> None:
        self.delete_calls.append(name)

    async def close(self) -> None:
        self.closed = True


class _UnreachableTeiClient:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    async def __aenter__(self) -> _UnreachableTeiClient:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def get(self, url: str) -> object:
        raise httpx.ConnectError("tei down")


def _mark_eval_collection_created(args: tuple[object, ...]) -> None:
    vector_store = args[1]
    client = getattr(vector_store, "_client")
    client.created.add(getattr(vector_store, "collection_name"))


def _use_uuid_hexes(monkeypatch, *values: str) -> None:
    hexes = iter(values)
    monkeypatch.setattr(
        cli.uuid, "uuid4", lambda: SimpleNamespace(hex=next(hexes))
    )


def test_save_baseline_with_in_memory_qdrant_exits_2(capsys) -> None:
    code = cli.main(
        ["--in-memory-qdrant", "--save-baseline", "baseline.json"]
    )

    assert code == 2
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--tolerance", "-0.1"],
        ["--tolerance", "nan"],
        ["--k", "1", "1"],
        ["--k", "0"],
    ],
)
def test_invalid_flags_exit_2(argv: list[str], capsys) -> None:
    assert cli.main(argv) == 2
    assert "error:" in capsys.readouterr().err


def test_missing_embedding_url_fails_fast(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "Settings", lambda: _settings(embedding_url=None))

    code = cli.main(["--in-memory-qdrant"])

    assert code == 2
    err = capsys.readouterr().err
    assert "EMBEDDING__URL" in err
    assert "make up" in err


def test_missing_vector_url_fails_fast(monkeypatch, capsys) -> None:
    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(
        cli, "Settings", lambda: _settings(vector_url=None)
    )

    code = cli.main([])

    assert code == 2
    err = capsys.readouterr().err
    assert "VECTOR__URL" in err
    assert "make up" in err


def test_unreachable_tei_fails_fast(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli.httpx, "AsyncClient", _UnreachableTeiClient)
    monkeypatch.setattr(cli, "Settings", lambda: _settings())

    code = cli.main(["--in-memory-qdrant"])

    assert code == 2
    err = capsys.readouterr().err
    assert "TEI is not reachable" in err
    assert "make up" in err


@pytest.mark.asyncio
async def test_probe_tei_uses_requested_timeout(monkeypatch) -> None:
    observed: dict[str, object] = {}

    class _HealthyTeiClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            observed.update(kwargs)

        async def __aenter__(self) -> _HealthyTeiClient:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def get(self, url: str) -> SimpleNamespace:
            observed["url"] = url
            return SimpleNamespace(status_code=200)

    monkeypatch.setattr(cli.httpx, "AsyncClient", _HealthyTeiClient)

    await cli._probe_tei("http://tei.local", timeout=37.5)

    assert observed["timeout"] == 37.5
    assert observed["url"] == "http://tei.local/health"


def test_unreachable_qdrant_fails_fast(monkeypatch, capsys) -> None:
    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    _UnreachableQdrantClient.instances.clear()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _UnreachableQdrantClient)
    monkeypatch.setattr(cli, "Settings", lambda: _settings())

    code = cli.main([])

    assert code == 2
    err = capsys.readouterr().err
    assert "Qdrant is not reachable" in err
    assert "make up" in err
    client = _UnreachableQdrantClient.instances[-1]
    assert client.delete_calls == []
    assert client.closed is True


@pytest.mark.asyncio
async def test_ephemeral_collection_is_deleted_on_success(monkeypatch) -> None:
    captured: dict[str, object] = {}
    observed_timeouts: list[float] = []

    async def _ready(url: str, timeout: float = 5.0) -> None:
        observed_timeouts.append(timeout)

    async def _fake_run(*args: object, **kwargs: object):
        _mark_eval_collection_created(args)
        captured["mode"] = kwargs.get("vector_store_mode")
        return make_report()

    _FakeQdrantClient.instances.clear()
    _FakeQdrantClient.collisions.clear()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _fake_run)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    report = await cli.run_live_eval(settings=_settings())

    assert report.suite == "retrieval"
    assert captured["mode"] == "qdrant"
    assert observed_timeouts == [30.0]
    client = _FakeQdrantClient.instances[-1]
    assert client.deleted
    assert all(name.startswith("felops_eval_") for name in client.deleted)
    assert "felops_knowledge" not in client.deleted
    assert client.closed is True


@pytest.mark.asyncio
async def test_ephemeral_collection_is_deleted_on_mid_run_exception(monkeypatch) -> None:
    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    async def _boom(*args: object, **kwargs: object):
        _mark_eval_collection_created(args)
        raise RuntimeError("mid-run failure")

    _FakeQdrantClient.instances.clear()
    _FakeQdrantClient.collisions.clear()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _boom)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    with pytest.raises(RuntimeError, match="mid-run failure"):
        await cli.run_live_eval(settings=_settings())

    client = _FakeQdrantClient.instances[-1]
    assert client.deleted
    assert all(name.startswith("felops_eval_") for name in client.deleted)
    assert "felops_knowledge" not in client.deleted
    assert client.closed is True


@pytest.mark.asyncio
async def test_in_memory_qdrant_never_deletes_a_collection(monkeypatch) -> None:
    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    async def _fake_run(*args: object, **kwargs: object):
        return make_report()

    _FakeQdrantClient.instances.clear()
    _FakeQdrantClient.collisions.clear()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _fake_run)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    await cli.run_live_eval(
        in_memory_qdrant=True,
        settings=_settings(vector_url=None),
    )

    client = _FakeQdrantClient.instances[-1]
    assert client.deleted == []
    assert client.closed is True


def _patch_live(monkeypatch, report) -> dict[str, object]:
    captured: dict[str, object] = {}

    async def _fake_run(
        config=None,
        *,
        in_memory_qdrant=False,
        settings=None,
        chunker=None,
    ):
        captured.update(
            {
                "config": config,
                "in_memory_qdrant": in_memory_qdrant,
                "settings": settings,
                "chunker": chunker,
            }
        )
        return report

    monkeypatch.setattr(cli, "run_live_eval", _fake_run)
    return captured


def test_output_flag_writes_report(monkeypatch, tmp_path: Path) -> None:
    report = make_report()
    _patch_live(monkeypatch, report)
    output = tmp_path / "nested" / "report.json"

    code = cli.main(["--output", str(output)])

    assert code == 0
    assert output.exists()
    assert load_report(output) == report


def test_default_cli_uses_heading_chunker(monkeypatch) -> None:
    captured = _patch_live(monkeypatch, make_report())

    assert cli.main([]) == 0
    assert isinstance(captured["chunker"], HeadingAwareChunker)


def test_fixed_chunker_flag_selects_fixed_size_chunker(monkeypatch) -> None:
    captured = _patch_live(monkeypatch, make_report())

    assert cli.main(["--chunker", "fixed"]) == 0
    assert isinstance(captured["chunker"], FixedSizeChunker)


def test_invalid_chunker_choice_exits_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--chunker", "nope"])

    assert excinfo.value.code == 2


def _set_chunking_env(
    monkeypatch,
    *,
    strategy: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    include_heading_context: bool = False,
) -> None:
    monkeypatch.setenv("INGESTION__CHUNKING__STRATEGY", strategy)
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_SIZE", str(chunk_size))
    monkeypatch.setenv(
        "INGESTION__CHUNKING__CHUNK_OVERLAP", str(chunk_overlap)
    )
    monkeypatch.setenv(
        "INGESTION__CHUNKING__INCLUDE_HEADING_CONTEXT",
        str(include_heading_context).lower(),
    )


def test_env_chunking_settings_drive_default_cli(monkeypatch) -> None:
    _set_chunking_env(monkeypatch, strategy="fixed")
    captured = _patch_live(monkeypatch, make_report())

    assert cli.main([]) == 0

    chunker = captured["chunker"]
    assert isinstance(chunker, FixedSizeChunker)
    assert chunker.config.chunk_size == 500
    assert chunker.config.chunk_overlap == 50
    assert chunker.index_identity == "fixed-v0:size=500:overlap=50"


def test_chunker_flag_overrides_strategy_and_keeps_settings_bounds(
    monkeypatch,
) -> None:
    _set_chunking_env(
        monkeypatch,
        strategy="heading",
        include_heading_context=False,
    )
    captured = _patch_live(monkeypatch, make_report())

    assert cli.main([]) == 0
    heading = captured["chunker"]
    assert isinstance(heading, HeadingAwareChunker)
    assert heading.config.chunk_size == 500
    assert heading.config.chunk_overlap == 50
    assert heading.include_heading_context is False

    assert cli.main(["--chunker", "fixed"]) == 0
    fixed = captured["chunker"]
    assert isinstance(fixed, FixedSizeChunker)
    assert fixed.config.chunk_size == 500
    assert fixed.config.chunk_overlap == 50


@pytest.mark.asyncio
async def test_run_live_eval_resolves_chunker_from_settings(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def _fake_run(*args: object, **kwargs: object):
        captured.update(kwargs)
        return make_report()

    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    _FakeQdrantClient.instances.clear()
    _FakeQdrantClient.collisions.clear()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _fake_run)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    _set_chunking_env(
        monkeypatch,
        strategy="heading",
        chunk_size=700,
        chunk_overlap=70,
        include_heading_context=False,
    )
    settings = _settings()

    await cli.run_live_eval(settings=settings, in_memory_qdrant=True)

    chunker = captured["chunker"]
    assert isinstance(chunker, HeadingAwareChunker)
    assert chunker.config.chunk_size == 700
    assert chunker.config.chunk_overlap == 70
    assert chunker.include_heading_context is False
    assert chunker.index_identity == "heading-v1:size=700:overlap=70:ctx=0"


def test_compare_and_fail_on_regression_exit_codes(
    monkeypatch, tmp_path: Path
) -> None:
    baseline = make_report(
        slices={"en_on_en": make_slice(doc_recall=0.9, section_recall=0.9)}
    )
    candidate = make_report(
        slices={"en_on_en": make_slice(doc_recall=0.5, section_recall=0.5)}
    )
    _patch_live(monkeypatch, candidate)
    baseline_path = tmp_path / "baseline.json"
    save_report(baseline, baseline_path)

    assert cli.main(["--compare", str(baseline_path)]) == 0
    assert (
        cli.main(
            ["--compare", str(baseline_path), "--fail-on-regression"]
        )
        == 1
    )
    assert (
        cli.main(
            [
                "--compare",
                str(baseline_path),
                "--fail-on-regression",
                "--tolerance",
                "1.0",
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "--compare",
                str(baseline_path),
                "--fail-on-regression",
                "--tolerance",
                "0.1",
            ]
        )
        == 1
    )


def test_fail_on_regression_exits_1_when_candidate_drops_baseline_slice(
    monkeypatch, tmp_path: Path
) -> None:
    baseline = make_report(
        slices={
            "en_on_en": make_slice(),
            "ar_on_ar": make_slice(),
        }
    )
    candidate = make_report(slices={"en_on_en": make_slice()})
    _patch_live(monkeypatch, candidate)
    baseline_path = tmp_path / "baseline.json"
    save_report(baseline, baseline_path)

    code = cli.main(
        ["--compare", str(baseline_path), "--fail-on-regression"]
    )

    assert code == 1


def test_json_output_is_valid(monkeypatch, capsys) -> None:
    _patch_live(monkeypatch, make_report())

    code = cli.main(["--json"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["suite"] == "retrieval"
    assert "slices" in payload


def test_json_output_with_comparison(monkeypatch, tmp_path: Path, capsys) -> None:
    baseline = make_report(slices={"en_on_en": make_slice(doc_recall=0.9)})
    candidate = make_report(slices={"en_on_en": make_slice(doc_recall=0.5)})
    _patch_live(monkeypatch, candidate)
    baseline_path = tmp_path / "baseline.json"
    save_report(baseline, baseline_path)

    code = cli.main(["--json", "--compare", str(baseline_path)])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"report", "comparison"}
    assert payload["comparison"]["has_regression"] is True


def test_fail_on_regression_requires_compare(capsys) -> None:
    code = cli.main(["--fail-on-regression"])

    assert code == 2
    assert "--fail-on-regression requires --compare" in capsys.readouterr().err


def test_missing_baseline_fails_before_running_the_eval(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    called: list[bool] = []

    async def _forbidden(*args: object, **kwargs: object):
        called.append(True)
        raise AssertionError("run_live_eval must not run")

    monkeypatch.setattr(cli, "run_live_eval", _forbidden)

    code = cli.main(["--compare", str(tmp_path / "missing.json")])

    assert code == 2
    assert "failed to load eval report" in capsys.readouterr().err
    assert called == []


def test_non_overlapping_ks_fails_before_running_the_eval(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    baseline = make_report(ks=(1,), slices={"en_on_en": make_slice(ks=(1,))})
    baseline_path = tmp_path / "baseline.json"
    save_report(baseline, baseline_path)
    called: list[bool] = []

    async def _forbidden(*args: object, **kwargs: object):
        called.append(True)
        raise AssertionError("run_live_eval must not run")

    monkeypatch.setattr(cli, "run_live_eval", _forbidden)

    code = cli.main(["--compare", str(baseline_path), "--k", "3"])

    assert code == 2
    assert "do not overlap" in capsys.readouterr().err
    assert called == []


def test_disjoint_baseline_slices_fail_before_running_the_eval(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    baseline = make_report(slices={"unknown_slice": make_slice()})
    baseline_path = tmp_path / "baseline.json"
    save_report(baseline, baseline_path)
    called: list[bool] = []

    async def _forbidden(*args: object, **kwargs: object):
        called.append(True)
        raise AssertionError("run_live_eval must not run")

    monkeypatch.setattr(cli, "run_live_eval", _forbidden)

    code = cli.main(["--compare", str(baseline_path)])

    assert code == 2
    assert "error: baseline and candidate slices do not overlap" in capsys.readouterr().err
    assert called == []


def test_non_json_comparison_prints_report_then_comparison(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    baseline = make_report(slices={"en_on_en": make_slice(doc_recall=0.9)})
    candidate = make_report(slices={"en_on_en": make_slice(doc_recall=0.5)})
    _patch_live(monkeypatch, candidate)
    baseline_path = tmp_path / "baseline.json"
    save_report(baseline, baseline_path)

    code = cli.main(["--compare", str(baseline_path)])

    assert code == 0
    output = capsys.readouterr().out
    assert "Retrieval eval: retrieval" in output
    assert "Comparison (" in output
    assert output.index("Retrieval eval: retrieval") < output.index("Comparison (")


def test_missing_vector_url_is_checked_before_tei_probe(
    monkeypatch, capsys
) -> None:
    probed: list[str] = []

    async def _record_probe(url: str, timeout: float = 5.0) -> None:
        probed.append(url)

    monkeypatch.setattr(cli, "_probe_tei", _record_probe)
    monkeypatch.setattr(cli, "Settings", lambda: _settings(vector_url=None))

    code = cli.main([])

    assert code == 2
    assert probed == []
    assert "VECTOR__URL" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_live_qdrant_retries_collection_name_collisions(monkeypatch) -> None:
    first_hex = "a" * 12
    second_hex = "b" * 12
    first_name = f"felops_eval_{first_hex}"
    second_name = f"felops_eval_{second_hex}"
    _use_uuid_hexes(monkeypatch, first_hex, second_hex)
    _FakeQdrantClient.instances.clear()
    _FakeQdrantClient.collisions.clear()
    _FakeQdrantClient.collisions.add(first_name)

    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    async def _fake_run(*args: object, **kwargs: object):
        _mark_eval_collection_created(args)
        return make_report()

    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _fake_run)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    await cli.run_live_eval(settings=_settings())

    client = _FakeQdrantClient.instances[-1]
    assert first_name in client.exists_checks
    assert second_name in client.exists_checks
    assert client.deleted == [second_name]
    assert first_name not in client.deleted


@pytest.mark.asyncio
async def test_live_qdrant_stops_after_five_collisions_without_deleting(
    monkeypatch,
) -> None:
    hexes = tuple(str(index) * 12 for index in range(1, 6))
    names = {f"felops_eval_{value}" for value in hexes}
    _use_uuid_hexes(monkeypatch, *hexes)
    _FakeQdrantClient.instances.clear()
    _FakeQdrantClient.collisions.clear()
    _FakeQdrantClient.collisions.update(names)

    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    with pytest.raises(
        cli.EvalEnvironmentError,
        match="could not allocate an unused ephemeral Qdrant collection name",
    ):
        await cli.run_live_eval(settings=_settings())

    client = _FakeQdrantClient.instances[-1]
    assert names.issubset(set(client.exists_checks))
    assert client.deleted == []
    assert client.closed is True


@pytest.mark.asyncio
async def test_cleanup_delete_failure_warns_without_masking(
    monkeypatch, caplog
) -> None:
    class _DeleteFails(_FakeQdrantClient):
        async def delete_collection(self, name: str) -> None:
            raise RuntimeError("delete failed")

    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    async def _fake_run(*args: object, **kwargs: object):
        _mark_eval_collection_created(args)
        return make_report()

    _DeleteFails.instances.clear()
    _DeleteFails.collisions.clear()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _fake_run)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _DeleteFails)

    with caplog.at_level(logging.WARNING, logger=cli.__name__):
        report = await cli.run_live_eval(settings=_settings())

    assert report.suite == "retrieval"
    assert "failed to delete ephemeral Qdrant collection" in caplog.text
    assert _DeleteFails.instances[-1].closed is True


@pytest.mark.asyncio
async def test_run_live_eval_forwards_adapter_overrides(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def _fake_run(*args: object, **kwargs: object):
        captured.update(kwargs)
        return make_report()

    async def _ready(url: str, timeout: float = 5.0) -> None:
        return None

    chunker = object()
    retriever_factory = object()
    monkeypatch.setattr(cli, "_probe_tei", _ready)
    monkeypatch.setattr(cli, "run_retrieval_eval", _fake_run)
    monkeypatch.setattr(cli, "AsyncQdrantClient", _FakeQdrantClient)

    await cli.run_live_eval(
        settings=_settings(),
        in_memory_qdrant=True,
        chunker=chunker,
        retriever_factory=retriever_factory,
    )

    assert captured["chunker"] is chunker
    assert captured["retriever_factory"] is retriever_factory
