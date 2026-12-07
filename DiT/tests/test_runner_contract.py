"""Exercise the real runner and receipts with tiny, dependency-free backends.

These doubles deliberately do not implement a diffusion algorithm. They expose
the runner's dispatch arguments, paired inputs, and observed call boundaries;
the native sampler contract tests separately check the actual sampling loop.
"""

from __future__ import annotations

import builtins
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from zcache_dit import cli, runner


POLICIES = ("linear", "remainder-ratio", "variance-optimal", "jet-smoothstep")


class TinyTensor:
    """Keep one scalar per batch item while supporting the runner's IO path."""

    def __init__(self, values, shape=None):
        self.values = tuple(values)
        self.shape = shape or (len(self.values), 4, 32, 32)

    def clone(self):
        return TinyTensor(self.values, self.shape)

    def __getitem__(self, item):
        values = self.values[item]
        return TinyTensor(values, (len(values), *self.shape[1:]))

    def __add__(self, value):
        return TinyTensor((item + value for item in self.values), self.shape)

    __radd__ = __add__

    def __mul__(self, value):
        return TinyTensor((item * value for item in self.values), self.shape)

    __rmul__ = __mul__

    def __truediv__(self, value):
        return self * (1 / value)

    def permute(self, *axes):
        return TinyTensor(self.values, tuple(self.shape[index] for index in axes))

    def to(self, *args, **kwargs):
        return self

    def numpy(self):
        return [[[[int(value)]]] for value in self.values]


def tiny_hash(tensor):
    """Make receipt comparisons sensitive to batch contents and shape."""
    encoded = json.dumps([tensor.shape, tensor.values]).encode()
    return hashlib.sha256(encoded).hexdigest()


def make_plan(tmp_path, mode, order):
    """Parse accepted policies publicly; inject aliases only for runner rejection."""
    args = cli.build_parser().parse_args([
        "compare", "--checkpoint", str(tmp_path / "checkpoint.pt"),
        "--output", str(tmp_path / "run"), "--device", "cpu",
        "--classes", "207,999", "--fusion-weight", mode if mode in POLICIES else "linear",
    ])
    plan = cli.plan_from_args(args)
    plan["max_order"] = order
    if mode not in POLICIES:
        plan["fusion_weight"] = mode
    return plan


@pytest.fixture
def backend(monkeypatch, tmp_path):
    """Stub heavyweight imports while retaining real run, observers, and JSON IO."""
    captured = SimpleNamespace(calls=[], seeds=[], noise_calls=0)
    torch = ModuleType("torch")
    torch.backends = SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
        cudnn=SimpleNamespace(allow_tf32=False),
    )
    torch.device = lambda name: SimpleNamespace(type=name)
    torch.set_grad_enabled = lambda enabled: None
    torch.manual_seed = captured.seeds.append
    torch.Generator = lambda **kwargs: SimpleNamespace(manual_seed=lambda seed: seed)
    torch.tensor = lambda values, **kwargs: TinyTensor(values, (len(values),))
    torch.cat = lambda tensors, **kwargs: TinyTensor(
        [value for tensor in tensors for value in tensor.values],
        (sum(tensor.shape[0] for tensor in tensors), *tensors[0].shape[1:]),
    )
    torch.load = lambda *args, **kwargs: {"ema": {"fake-weight": 1}}
    torch.inference_mode = nullcontext
    torch.isfinite = lambda value: SimpleNamespace(all=lambda: True)
    torch.clamp = lambda value, *args: value
    torch.uint8 = "uint8"

    def randn(*shape, **kwargs):
        captured.noise_calls += 1
        return TinyTensor(range(shape[0]), shape)

    torch.randn = randn

    class Model:
        """Model construction remains observable without allocating weights."""

        def __init__(self, **kwargs):
            captured.model_init = kwargs

        def load_state_dict(self, state, strict):
            assert state == {"fake-weight": 1} and strict is True

        def to(self, device):
            return self

        def eval(self):
            return self

        def forward_with_cfg(self, *args, **kwargs):
            raise AssertionError("The backend double should not execute model math")

    class VAE(Model):
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return VAE()

        def decode(self, latent):
            return SimpleNamespace(sample=latent)

    class Diffusion:
        """Issue distinct boundary events so real receipts must observe dispatch."""

        def ddim_sample(self, model, latent, timestep, **kwargs):
            return latent

        def p_sample(self, model, latent, timestep, **kwargs):
            return latent

        def capture(self, method, shape, kwargs):
            captured.calls.append({"method": method, "shape": shape, **kwargs})

        def ddim_sample_loop(self, model, shape, **kwargs):
            self.capture("full", shape, kwargs)
            self.ddim_sample(model, kwargs["noise"], [SimpleNamespace(item=lambda: 49)])
            return kwargs["noise"] + 10

        def zigzag_taylor_ddim_sample_loop(self, model, shape, **kwargs):
            method = "taylorseer" if kwargs["pure_taylor"] else "zcache"
            self.capture(method, shape, kwargs)
            timestep = [SimpleNamespace(item=lambda: 48)]
            self.ddim_sample(model, kwargs["noise"], timestep, cache_dict={"type": "predict"})
            if method == "zcache":
                self.p_sample(model, kwargs["noise"], timestep, cache_dict={"type": "full"})
                self.ddim_sample(model, kwargs["noise"], timestep, cache_dict={
                    "type": "predict", "merge_features": True, "update_merged_features": True,
                })
            return kwargs["noise"] + (20 if method == "taylorseer" else 30)

    def save_image(value):
        # Actual files let the runner's unmodified file hashing cover output IO.
        return SimpleNamespace(save=lambda path: Path(path).write_text(json.dumps(value)))

    modules = {
        "torch": torch,
        "numpy": SimpleNamespace(asarray=lambda value: value),
        "diffusers": SimpleNamespace(AutoencoderKL=VAE),
        "PIL": SimpleNamespace(Image=SimpleNamespace(fromarray=save_image)),
        "zcache_dit.vendor.diffusion": SimpleNamespace(create_diffusion=lambda steps: Diffusion()),
        "zcache_dit.vendor.models": SimpleNamespace(DiT_models={"DiT-XL/2": Model}),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner, "tensor_sha256", tiny_hash)
    monkeypatch.setattr(runner, "_resolve_vae", lambda *args: (tmp_path, {"use_safetensors": True}))
    monkeypatch.setattr(runner, "_runtime", lambda *args: {"test_backend": "no-torch"})
    monkeypatch.setattr(runner, "_source_hashes", lambda: {"test_backend": "stubbed"})
    return captured


@pytest.mark.parametrize("mode", POLICIES)
@pytest.mark.parametrize("order", [1, 2])
def test_actual_runner_dispatch_and_receipts_preserve_selected_fusion(tmp_path, backend, mode, order):
    """Only Z consumes fusion; paired arms retain their own effective settings."""
    plan = make_plan(tmp_path, mode, order)
    Path(plan["checkpoint"]).write_bytes(b"tiny test checkpoint")
    result = runner.run(plan)

    full, taylor, zcache = backend.calls
    assert [call["method"] for call in backend.calls] == ["full", "taylorseer", "zcache"]
    assert "fusion_fn" not in full and "max_order" not in full
    assert taylor["fusion_fn"] is None and taylor["pure_taylor"] is True
    assert zcache["fusion_fn"] == mode and zcache["pure_taylor"] is False
    for call in (taylor, zcache):
        assert call["max_order"] == order
        assert call["forecast_steps"] == plan["n"]

    # Each method gets its own clone of one initial CFG batch and reset RNG.
    assert backend.noise_calls == 1
    assert backend.seeds == [plan["seed"]] * 3
    assert len({id(call["noise"]) for call in backend.calls}) == 3
    assert {call["noise"].values for call in backend.calls} == {(0, 1, 0, 1)}
    assert {call["model_kwargs"]["y"].values for call in backend.calls} == {(207, 999, 1000, 1000)}

    output = Path(plan["output"])
    assert json.loads((output / "config.json").read_text()) == plan
    assert json.loads((output / "summary.json").read_text()) == result
    assert result["fusion_weight"] == mode
    assert result["status"] == "complete"
    assert {record["initial_latent_sha256"] for record in result["methods"]} == {
        result["shared_initial_latent_sha256"],
    }
    assert len({record["final_latent_sha256"] for record in result["methods"]}) == 3
    for record, call in zip(result["methods"], backend.calls, strict=True):
        method = record["method"]
        assert record["fusion_weight"] == (mode if method == "zcache" else None)
        assert record["initial_latent_sha256"] == tiny_hash(call["noise"])
        assert json.loads((output / method / "record.json").read_text()) == record
        events = json.loads((output / method / "events.json").read_text())
        assert record["counts"]["total_model_calls"] == len(events) == (3 if method == "zcache" else 1)
        assert record["counts"]["future_anchor_probe_calls"] == (1 if method == "zcache" else 0)
        assert record["counts"]["replay_endpoint_updates"] == (1 if method == "zcache" else 0)
        assert record["counts"]["primary_calls"] == (2 if method == "zcache" else 1)
        assert [image["class_id"] for image in record["images"]] == plan["classes"]
        for image in record["images"]:
            assert runner.file_sha256(output / image["file"]) == image["sha256"]


@pytest.mark.parametrize("mode", ["log", "legacy-log", "original-linear"])
@pytest.mark.parametrize("checkpoint_exists", [False, True])
def test_actual_runner_rejects_aliases_before_files_or_heavy_imports(
    tmp_path, monkeypatch, mode, checkpoint_exists,
):
    """Invalid direct plans fail before checkpoint checks, output claims, or imports."""
    plan = make_plan(tmp_path, mode, 1)
    if checkpoint_exists:
        Path(plan["checkpoint"]).write_bytes(b"unused checkpoint")
    imported = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"numpy", "torch", "diffusers", "PIL", "huggingface_hub"}:
            imported.append(name)
            raise AssertionError(f"Invalid fusion attempted heavyweight import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match="fusion"):
        runner.run(plan)
    assert imported == []
    assert not Path(plan["output"]).exists()


@pytest.mark.parametrize("force", [False, True])
def test_runner_forwards_and_records_final_full(tmp_path, backend, force):
    """Check public flags pass through the actual runner without altering Full DDIM."""
    plan = make_plan(tmp_path, "linear", 1)
    plan["force_final_full"] = force
    Path(plan["checkpoint"]).write_bytes(b"tiny test checkpoint")
    result = runner.run(plan)
    full, taylor, zcache = backend.calls
    assert "force_final_full" not in full
    assert taylor["force_final_full"] is force and zcache["force_final_full"] is force
    assert result["force_final_full"] is force
    assert [row["force_final_full"] for row in result["methods"]] == [None, force, force]
    assert json.loads((Path(plan["output"]) / "config.json").read_text())["force_final_full"] is force


def test_pre_schedule_plan_runs_standard_zcache(tmp_path, backend):
    plan = make_plan(tmp_path, "linear", 1)
    del plan["zcache_schedule"]
    Path(plan["checkpoint"]).write_bytes(b"tiny checkpoint")
    result = runner.run(plan)
    assert [call["method"] for call in backend.calls] == ["full", "taylorseer", "zcache"]
    assert result["methods"][-1]["zcache_schedule"] == "standard"


def test_april_compare_dispatches_only_z_and_prices_observed_calls(tmp_path, backend, monkeypatch):
    plan = cli.plan_from_args(cli.build_parser().parse_args([
        "compare", "--checkpoint", str(tmp_path / "checkpoint.pt"), "--output", str(tmp_path / "run"),
        "--device", "cpu", "--n", "7", "--zcache-schedule", "april-2025", "--force-final-full",
    ]))
    Path(plan["checkpoint"]).write_bytes(b"tiny checkpoint")

    def april(diffusion, model, shape, **kwargs):
        # A single observed call intentionally differs from the plan to check receipt accounting.
        diffusion.capture("april", shape, kwargs)
        diffusion.ddim_sample(model, kwargs["noise"], [SimpleNamespace(item=lambda: 0)],
                              cache_dict={"type": "full"})
        return kwargs["noise"]

    monkeypatch.setattr(runner, "april_zcache_sample_loop", april)
    result = runner.run(plan)
    full, taylor, historical = backend.calls
    assert [full["method"], taylor["method"], historical["method"]] == ["full", "taylorseer", "april"]
    assert taylor["max_order"] == 1 and taylor["num_steps_before_cache"] == 1
    assert historical["forecast_steps"] == 7 and historical["force_final_full"] is True
    full_record, taylor_record, z_record = result["methods"]
    assert full_record["zcache_schedule"] is None and taylor_record["zcache_schedule"] is None
    assert z_record["zcache_schedule"] == "april-2025"
    assert z_record["block_flops_per_image"] == 474705624064
    assert z_record["counts"]["full_calls"] == 1
