"""Strict, content-addressed artifacts for FLUX experiment shards."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_SAMPLE_FIELDS = frozenset(
    {
        "manifest_digest",
        "pair_key",
        "prompt_index",
        "prompt",
        "prompt_sha256",
        "seed",
        "initial_latent_sha256",
        "method_config",
        "schedule",
        "counts",
        "output_sha256",
        "runtime",
    }
)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize identity payloads with one stable representation."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_bytes(canonical_json_bytes(payload) + b"\n")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(slots=True)
class RunWriter:
    """Create one non-overwriting rank-local run directory."""

    run_dir: Path
    manifest: dict[str, Any]
    rank: int = 0

    @classmethod
    def create(
        cls,
        output_root: Path,
        run_id: str,
        manifest_payload: Mapping[str, Any],
        *,
        rank: int = 0,
    ) -> RunWriter:
        if not run_id or "/" in run_id or run_id in {".", ".."}:
            raise ValueError("run_id must be a non-empty path component")
        run_dir = output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "images").mkdir()
        (run_dir / "logs").mkdir()
        manifest = dict(manifest_payload)
        manifest["run_id"] = run_id
        manifest["manifest_digest"] = digest_json(manifest)
        write_json(run_dir / "manifest.json", manifest)
        (run_dir / f"samples.rank{rank:04d}.jsonl").touch()
        return cls(run_dir=run_dir, manifest=manifest, rank=rank)

    @property
    def sample_path(self) -> Path:
        return self.run_dir / f"samples.rank{self.rank:04d}.jsonl"

    def append_sample(self, record: Mapping[str, Any]) -> None:
        payload = dict(record)
        missing = REQUIRED_SAMPLE_FIELDS - payload.keys()
        if missing:
            raise ValueError(f"sample record is missing fields: {sorted(missing)}")
        if payload["manifest_digest"] != self.manifest["manifest_digest"]:
            raise ValueError("sample manifest digest does not match run manifest")
        line = canonical_json_bytes(payload) + b"\n"
        descriptor = os.open(self.sample_path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(descriptor, line)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def finalize(self, summary: Mapping[str, Any]) -> None:
        write_json(self.run_dir / "summary.json", dict(summary))
        checksum_paths = [
            path
            for path in sorted(self.run_dir.rglob("*"))
            if path.is_file() and path.name != "SHA256SUMS"
        ]
        lines = [
            f"{sha256_file(path)}  {path.relative_to(self.run_dir).as_posix()}"
            for path in checksum_paths
        ]
        (self.run_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = REQUIRED_SAMPLE_FIELDS - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number} missing {sorted(missing)}")
            rows.append(row)
    return rows


def strict_merge(
    *,
    manifest: Mapping[str, Any],
    shard_paths: Sequence[Path],
    expected_pair_keys: Iterable[str],
) -> list[dict[str, Any]]:
    """Merge only complete, duplicate-free shards from one manifest."""

    manifest_digest = manifest.get("manifest_digest")
    if not isinstance(manifest_digest, str):
        raise ValueError("manifest has no digest")
    rows = [row for path in shard_paths for row in read_jsonl(path)]
    if any(row["manifest_digest"] != manifest_digest for row in rows):
        raise ValueError("shards contain mixed manifest digests")
    counts = Counter(row["pair_key"] for row in rows)
    duplicates = sorted(key for key, count in counts.items() if count != 1)
    if duplicates:
        raise ValueError(f"pair keys must occur exactly once: {duplicates[:5]}")
    expected = set(expected_pair_keys)
    actual = set(counts)
    if actual != expected:
        raise ValueError(
            f"incomplete coverage: missing={sorted(expected - actual)[:5]}, "
            f"unexpected={sorted(actual - expected)[:5]}"
        )
    return sorted(rows, key=lambda row: (row["prompt_index"], row["pair_key"]))


def assert_base_z_pair(base: Mapping[str, Any], plus_z: Mapping[str, Any]) -> None:
    """Require exact primary schedule and input identity for paired evidence."""

    identity_fields = (
        "pair_key",
        "prompt_sha256",
        "seed",
        "initial_latent_sha256",
    )
    mismatches = [field for field in identity_fields if base[field] != plus_z[field]]
    if base["schedule"] != plus_z["schedule"]:
        mismatches.append("schedule")
    if mismatches:
        raise ValueError(f"Base/+Z pair mismatch: {mismatches}")
