# Run a HunyuanVideo experiment

Run all commands in this guide from the **HunyuanVideo project directory**,
where `pyproject.toml` is located, rather than from this `experiments/` directory.
The project is self-contained and does not require another model package.

The public interface provides one `legacy-zcache` sample command with four
fusion policies: `linear` (default), `remainder-ratio`, `variance-optimal` and
`jet-smoothstep`. The method name identifies the native 13B sampler; it does
not select the replaced logarithmic rule. There is no Full/Base comparison
command. GPU generation and policy comparisons remain unvalidated.

## 1. Install and inspect the CPU interface

```bash
uv sync --frozen --python 3.10.20 --extra dev
.venv/bin/zcache-hunyuanvideo --help
.venv/bin/python -m pytest
.venv/bin/zcache-hunyuanvideo sample \
  --method legacy-zcache --fusion-weight linear \
  --model-root models/prepared-checkpoints \
  --prompt 'A cat walks on the grass, realistic style.' \
  --seed 0 --steps 50 --warmup 3 --forecast-steps 6 \
  --max-order 1 --height 480 --width 640 --frames 65 --fps 24 \
  --output experiments/runs/linear-001 --dry-run
```

The dry run prints effective configuration without importing Torch, inspecting
weights, creating the output directory or generating a video. Model paths may
be placeholders at this stage. `pyproject.toml` and `uv.lock` configure this
CPU environment; the lock does not include a validated GPU runtime.

## 2. Prepare the optional GPU runtime and native model

Follow [installation and GPU prerequisites](../README.md#installation-and-configuration-inspection)
and the [native checkpoint layout](../README.md#native-checkpoint-layout).
`requirements-reference.txt` is an unvalidated installation reference, not a
runtime lock. The native backend needs compatible CUDA, PyTorch and
FlashAttention v2. Model weights and tokenizer assets must already be local;
the sample command loads them offline.

`models/prepared-checkpoints/` is a convenient local location. Another complete
native checkpoint directory may be passed using `--model-root`. It must contain
the original 13B HunyuanVideo transformer and VAE plus the preprocessed Llama
text encoder and CLIP-L text encoder. It is not a Diffusers model directory or
a HunyuanVideo-1.5 checkpoint. Models retain their own licenses; see
[source and license details](../README.md#source-modifications-and-licenses).

## 3. Attempt one video generation

After validating the optional runtime and preparing the model files:

```bash
.venv/bin/zcache-hunyuanvideo sample \
  --method legacy-zcache --fusion-weight linear \
  --model-root models/prepared-checkpoints \
  --prompt 'A cat walks on the grass, realistic style.' \
  --seed 0 --steps 50 --warmup 3 --forecast-steps 6 \
  --max-order 1 --height 480 --width 640 --frames 65 --fps 24 \
  --output experiments/runs/linear-001
```

The output directory must not already exist. Use a new run name for a retry or
a changed configuration. The runner records the CLI settings in `config.json`;
this receipt is an output, not an input configuration file. No `--config`
argument is required or supported.

The command uses BF16 transformer computation, FP16 VAE computation, embedded
guidance 6, CFG scale 1, reversed flow with shift 7, and **linear** fusion.
The optional `--cpu-offload` path also needs independent GPU validation.

To inspect another policy without loading a model, use the same dry-run command
with `--fusion-weight remainder-ratio`, `--fusion-weight variance-optimal` or
`--fusion-weight jet-smoothstep`. For an actual policy comparison after runtime
validation, repeat the generation command with one of those values and a new
output directory such as `experiments/runs/remainder-ratio-001`. Keep the model,
prompt, seed, resolution, frame count, steps, Taylor order and all other settings
fixed. Check the recorded policy in each run's `config.json`.

Use `--max-order 1` to compare the definitions shared with canonical
first-order FLUX and DiT. The native `--max-order 2` option follows DiT's
order-aware rules, including quintic `jet-smoothstep`; it is a separate
configuration. The name `variance-optimal` identifies a weighting rule and
does not establish that it produces the best video.

These separate runs do not share a prepared latent in memory, and a matching
seed alone is not proof of numerical input identity. Record the same runtime
and model inventory, preserve every receipt, and investigate any input drift
before interpreting policy differences. The new policies intentionally replace
the recovered logarithmic weights, so exact parity with those historical
outputs is not an acceptance condition.

## 4. Inspect the observed result

A completed run contains:

```text
experiments/runs/linear-001/
  video.mp4
  config.json
  model-inventory.json
  execution.json
  summary.json
  SHA256SUMS
```

Require `summary.json` to report `status: complete`, a nonempty video and
matching file checksums. The runner checks the observed seed, finite decoded
values and a decoded shape of `[1, 3, 65, 480, 640]` for the example above. A
failed run instead keeps `status: failed` and partial execution observations;
it does not become a successful video generation because configuration or
model checks passed.

`execution.json` records completed transformer, scheduler and prediction calls.
Completed prediction counts must be positive and match their corresponding
started/completed transformer and scheduler counts. At least one Taylor call
and one merged-feature event must be observed. Do not substitute an estimated
schedule or counts from a different model for these observations.

The model inventory hashes JSON configuration files and records weight sizes.
It does not attest the model-weight bytes or establish historical model
identity. Timing measures one cold prediction call, including conditioning,
denoising and VAE decoding; encoding and video hashing occur afterward. This
is not a warmed latency benchmark or evidence of image/video quality gains.

Keep any additional inspection notes or verification reports in
`experiments/validation/`. That directory, `experiments/runs/`, and `models/`
are ignored local assets. Preserve failed attempts and create a fresh run
directory when retrying. CPU tests and dry runs remain separate from actual
GPU execution, historical numerical parity and paper reproduction.
