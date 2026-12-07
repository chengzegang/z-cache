# DiT experiments

Run every command in this guide from the `DiT/` project directory, not from
`experiments/`. This project is self-contained. Its
[main guide](../README.md) describes the candidate runtime, checkpoint source,
model licenses and preserved sampling semantics.

Configuration is the project's `pyproject.toml`, `uv.lock` and CLI arguments.
There is no `--config` option or required experiment JSON input. Real runs write
their effective settings and model/runtime identities as receipts.

## CPU checks and a dry run

```bash
uv sync --frozen --python 3.12.3 --extra dev
uv run --no-sync pytest
uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --classes 207 --steps 50 --n 6 --seed 0 \
  --output experiments/runs/planned-n6 --dry-run
```

The dry run prints resolved settings without importing Torch, loading weights,
checking model availability or creating the output directory. CPU tests cover
sampler control flow, fusion weights and CLI contracts. Neither is evidence of
GPU generation.

## Prepare models and runtime

Place the separately obtained DiT-XL/2 256 checkpoint at
`models/DiT-XL-2-256x256.pt`. The checkpoint source and reference hash are in the
[checkpoint instructions](../README.md#checkpoints). For the default remote
VAE, the CLI resolves `stabilityai/sd-vae-ft-ema` at the pinned revision shown
there. To use a prepared local VAE, put its configuration and weight file in
`models/sd-vae-ft-ema/` and add `--vae models/sd-vae-ft-ema` to a generation
command. A dry run does not verify that either model is available.

```bash
uv sync --frozen --python 3.12.3 --extra runtime --extra dev
```

Use a CUDA-capable device and the candidate runtime specified in the main
guide. Model files, runtime caches and virtual environments are local assets;
they are not part of the source distribution. `uv run --no-sync` retains the
runtime dependencies installed by this command.

## Matched comparisons at N=6 and N=8

Each invocation loads the model and VAE once, then runs Full DDIM, TaylorSeer
and Z-Cache with cloned copies of the same initial noise and labels. `--n`
accepts a single integer, so use separate run directories for N=6 and N=8:

```bash
uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --classes 207 --steps 50 --n 6 --seed 0 --cfg-scale 1.5 \
  --output experiments/runs/compare-n6-seed0

uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --classes 207 --steps 50 --n 8 --seed 0 --cfg-scale 1.5 \
  --output experiments/runs/compare-n8-seed0
```

The defaults use 256 × 256 images, first-order Taylor history, one warmup
anchor and `linear` fusion. To run a single method, replace `compare` with
`sample --method full`, `sample --method taylorseer` or `sample --method zcache`
and choose a new output directory. Existing output directories are refused.

## Select a fusion policy

Both `sample` and `compare` accept `--fusion-weight` with one of `linear`,
`remainder-ratio`, `variance-optimal` or `jet-smoothstep`; the default is
`linear`. It affects only the `zcache` method. In `compare`, Full DDIM and
past-only TaylorSeer retain their own unchanged computation paths.
The [fusion-policy definitions](../README.md#fusion-policies) describe the
future-anchor weights for this interface's fixed Taylor order 1.

For example, keep the checkpoint, labels, seed, N and other settings fixed
while selecting `jet-smoothstep`:

```bash
uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --classes 207 --steps 50 --n 6 --seed 0 --cfg-scale 1.5 \
  --fusion-weight jet-smoothstep \
  --output experiments/runs/compare-n6-jet-smoothstep-seed0
```

Replace that value with `remainder-ratio`, `variance-optimal` or `linear` to
run another policy, using a distinct output directory each time. Add
`--dry-run` to inspect the requested policy before loading any models. These
are alternative fusion weights, not an automatic policy sweep, a change to N,
or a claim that any policy improves image quality. `--n` still accepts one
integer per command.

## Inspect the evidence

A completed run contains `config.json`, `model.json`, `runtime.json`,
`source.json` and `summary.json`. Each method subdirectory contains images,
`record.json` and `events.json`. A failed run preserves `FAILED.json` and any
completed artifacts; it must not be counted as a successful comparison.

Check initial-noise identity across methods, the actual checkpoint and VAE
hashes, seed, class IDs, selected/effective fusion policy, runtime settings,
produced images and execution events.
At 50 configured steps and N=6, the retained loop contracts are:

| Method | Primary calls | FULL calls | Replay calls | Total model calls |
| --- | ---: | ---: | ---: | ---: |
| Full DDIM | 50 | 50 | 0 | 50 |
| TaylorSeer | 49 | 10 | 0 | 49 |
| Z-Cache | 50 | 10 | 36 | 86 |

TaylorSeer omits the step-zero transition. For N=6, Z-Cache includes it;
its 50 primary calls comprise 44 DDIM calls and six future-anchor `p_sample`
probes. Its 36 replay calls include six endpoint updates. Read the measured
counts for N=8 from its own receipts; do not reuse the N=6 counts or infer
equal total work from the requested 50 steps.

Generation-plus-decode timings include instrumentation and possible first-use
compilation. They are diagnostic measurements, not a warmed latency benchmark.
Source release 0.6.0 / package 0.2.0 makes no new GPU-generation or numerical
parity claim. A source-parity check must compare the same checkpoint, VAE,
labels, noise, runtime and sampler configuration against the recorded source.

Keep local run artifacts under `experiments/runs/` and any validation reports
under `experiments/validation/`; both directories are ignored and excluded from
source packages. Record skipped, failed and passed checks separately.
