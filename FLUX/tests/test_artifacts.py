import json
from pathlib import Path

import pytest

from zcache_flux.artifacts import RunWriter, assert_base_z_pair, strict_merge


def _record(manifest_digest: str, pair_key: str) -> dict:
    return {
        "manifest_digest": manifest_digest,
        "pair_key": pair_key,
        "prompt_index": 0,
        "prompt": "test",
        "prompt_sha256": "a" * 64,
        "seed": 0,
        "initial_latent_sha256": "b" * 64,
        "method_config": {"method": "full"},
        "schedule": {"digest": "c" * 64},
        "counts": {"FULL": 50},
        "output_sha256": "d" * 64,
        "runtime": {"python": "3.12.3"},
    }


def test_run_writer_refuses_overwrite_and_emits_contract(tmp_path: Path) -> None:
    writer = RunWriter.create(tmp_path, "run-001", {"experiment": "test"})
    writer.append_sample(_record(writer.manifest["manifest_digest"], "pair-0"))
    writer.finalize({"status": "complete"})
    assert (writer.run_dir / "manifest.json").is_file()
    assert (writer.run_dir / "samples.rank0000.jsonl").is_file()
    assert (writer.run_dir / "summary.json").is_file()
    assert (writer.run_dir / "images").is_dir()
    assert (writer.run_dir / "logs").is_dir()
    assert (writer.run_dir / "SHA256SUMS").is_file()
    with pytest.raises(FileExistsError):
        RunWriter.create(tmp_path, "run-001", {"experiment": "test"})


def test_strict_merge_rejects_duplicate_pair_keys(tmp_path: Path) -> None:
    writer = RunWriter.create(tmp_path, "run", {"experiment": "test"})
    record = _record(writer.manifest["manifest_digest"], "pair-0")
    writer.append_sample(record)
    writer.append_sample(record)
    with pytest.raises(ValueError, match="exactly once"):
        strict_merge(
            manifest=writer.manifest,
            shard_paths=[writer.sample_path],
            expected_pair_keys=["pair-0"],
        )


def test_base_z_pair_requires_exact_schedule() -> None:
    base = _record("a" * 64, "pair-0")
    plus = json.loads(json.dumps(base))
    plus["schedule"]["digest"] = "x" * 64
    with pytest.raises(ValueError, match="schedule"):
        assert_base_z_pair(base, plus)
