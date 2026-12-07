"""Test production observers and local model identity without loading Torch."""

from __future__ import annotations

import hashlib

import pytest

from zcache_dit.receipts import ExecutionTracker, write_json
from zcache_dit.runner import _install_observers, _resolve_vae


class Scalar:
    """The only tensor operation needed by the production observer."""

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class StubDiffusion:
    """Return distinct sentinels to detect wrapper dispatch or result changes."""

    def ddim_sample(self, model, latent, timestep, **kwargs):
        return {"sample": "ddim-output"}

    def p_sample(self, model, latent, timestep, **kwargs):
        return {"sample": "probe-output"}


def test_observer_preserves_dispatch_and_snapshots_cache_before_later_mutation():
    diffusion = StubDiffusion()
    tracker = ExecutionTracker()
    _install_observers(diffusion, tracker)
    cache = {"type": "full", "merge_features": False}
    assert diffusion.p_sample(None, None, [Scalar(43)], cache_dict=cache) == {"sample": "probe-output"}
    cache.update(type="taylor", merge_features=True, update_merged_features=True)
    assert diffusion.ddim_sample(None, None, [Scalar(43)], cache_dict=cache) == {"sample": "ddim-output"}
    cache.update(type="full", merge_features=False, update_merged_features=False)
    assert tracker.events == [
        {"kind": "probe", "step": 43, "execution": "full", "replay": False, "endpoint_update": False},
        {"kind": "ddim", "step": 43, "execution": "predict", "replay": True, "endpoint_update": True},
    ]
    assert tracker.summary()["future_anchor_probe_calls"] == 1
    assert tracker.summary()["replay_endpoint_updates"] == 1


def test_uncached_ddim_is_counted_as_full():
    diffusion = StubDiffusion()
    tracker = ExecutionTracker()
    _install_observers(diffusion, tracker)
    diffusion.ddim_sample(None, None, [Scalar(49)])
    assert tracker.summary()["full_calls"] == 1
    assert tracker.summary()["primary_ddim_calls"] == 1


def test_failed_model_operation_is_not_recorded_as_completed():
    diffusion = StubDiffusion()

    def fail(*args, **kwargs):
        raise RuntimeError("model operation failed")

    diffusion.p_sample = fail
    tracker = ExecutionTracker()
    _install_observers(diffusion, tracker)
    with pytest.raises(RuntimeError, match="model operation failed"):
        diffusion.p_sample(None, None, [Scalar(43)], cache_dict={"type": "full"})
    assert tracker.events == []


def test_local_vae_identity_tracks_the_selected_file_and_config(tmp_path):
    config = tmp_path / "config.json"
    safe_weights = tmp_path / "diffusion_pytorch_model.safetensors"
    config.write_bytes(b'{"_class_name":"AutoencoderKL"}')
    safe_weights.write_bytes(b"selected-weights")
    # The loader explicitly receives use_safetensors=True, so an unused bin
    # file should not silently replace the content identity in the receipt.
    (tmp_path / "diffusion_pytorch_model.bin").write_bytes(b"unused-weights")
    resolved, identity = _resolve_vae(str(tmp_path), "unused-local-revision")
    assert resolved == tmp_path
    assert identity["source"] == "local-directory"
    assert identity["resolved_revision"] is None
    assert identity["use_safetensors"] is True
    assert identity["files"] == {
        path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        for path in (config, safe_weights)
    }


def test_missing_local_vae_does_not_become_a_hub_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="local VAE directory"):
        _resolve_vae(str(tmp_path / "missing"), "revision")


def test_receipts_refuse_overwriting_completed_evidence(tmp_path):
    receipt = tmp_path / "receipt.json"
    write_json(receipt, {"status": "complete"})
    original = receipt.read_bytes()
    with pytest.raises(FileExistsError):
        write_json(receipt, {"status": "replacement"})
    assert receipt.read_bytes() == original
