# FLUX experiments

Run every command from the **FLUX project directory** containing
`pyproject.toml`, not from this `experiments/` directory. This guide uses only
files and commands supplied by the FLUX project.

Environment configuration is in [`pyproject.toml`](../pyproject.toml) and
[`uv.lock`](../uv.lock). Inference settings are CLI arguments; a real run records
them in its `manifest.json`. There is no separate JSON configuration input.
Local weights belong in `models/`, generated runs in `experiments/runs/`, and
validation reports in `experiments/validation/`. These directories are ignored
and excluded from source releases.

## Inspect the default comparison on CPU

```bash
uv sync --frozen --python 3.12.3 --extra dev
uv run --no-sync zcache --help
uv run --no-sync zcache compare \
  --n 6 8 --fusion-weight linear \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --seed 0 --steps 50 --height 1024 --width 1024 \
  --dtype bfloat16 --guidance 3.5 --max-sequence-length 512 \
  --dry-run
```

The dry run prints configuration and five planned schedules. It does not load
weights, import the GPU runtime, create a run directory or prove model access.
The default model is `black-forest-labs/FLUX.1-dev`, revision
`3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`.

## Run a five-arm smoke comparison

Prepare an authorized complete Diffusers snapshot in `models/FLUX.1-dev`
following [model preparation](../README.md#model-preparation). The directory
must contain `model_index.json`, the transformer, VAE, scheduler, both text
encoders and both tokenizers. Follow the snapshot's model license separately
from this package's code license.

Use the pinned Linux/CUDA runtime on a suitable NVIDIA GPU; the reference
hardware is an A100 with 80 GB of memory. From the same FLUX project directory:

```bash
uv sync --frozen --python 3.12.3 --extra runtime --extra dev
uv run --no-sync zcache compare \
  --model ./models/FLUX.1-dev --local-files-only \
  --n 6 8 --fusion-weight linear \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --seed 0 --steps 50 --height 1024 --width 1024 \
  --dtype bfloat16 --guidance 3.5 --max-sequence-length 512 \
  --output experiments/runs/smoke-n6-n8
```

`--no-sync` preserves the installed runtime extras. The local snapshot is
identified by its recorded component hashes; a directory name alone does not
attest the pinned revision. The command prepares prompt conditioning and the
initial latent once, then gives each arm an isolated copy. All arms use
first-order Taylor history where applicable; the command explicitly selects
`linear` fusion for the Z-Cache arms.
The first three denoising steps are FULL warmup anchors. Replay includes each
closed window's closing step. By default a partial tail ends on the predictor.
Pass `--force-final-full` to either command to promote its final prediction. For
the 50-step N=6 example, the last five steps (45 through 49) are replayed from
anchor 44 in the Z-Cache arm. Both cached arms still take 50 primary steps.

For a single Z-Cache image, use the same model and input settings with
`zcache sample --method zcache --n 6`; see the
[single-image example](../README.md#generate-an-image). Every real command needs
a fresh output directory. If a run fails, preserve its failed `summary.json`
and partial artifacts, then choose a new output directory for a retry.

## Compare fusion policies

`sample` and `compare` both accept `--fusion-weight linear`,
`--fusion-weight remainder-ratio`, `--fusion-weight variance-optimal` and
`--fusion-weight jet-smoothstep`. The default is `linear`. A `compare` invocation
uses one selected policy for both Z-Cache N values and also runs its Full/Base
references. Full and Base do not perform past/future feature fusion.

After preparing the same runtime and model, change only the policy and output
directory. For example, from the FLUX project directory:

```bash
uv run --no-sync zcache compare \
  --model ./models/FLUX.1-dev --local-files-only \
  --n 6 8 --fusion-weight jet-smoothstep \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --seed 0 --steps 50 --height 1024 --width 1024 \
  --dtype bfloat16 --guidance 3.5 --max-sequence-length 512 \
  --output experiments/runs/jet-smoothstep-n6-n8
```

Add `--dry-run` to inspect settings without GPU execution. Repeat with
`remainder-ratio` or `variance-optimal` and distinct output directories for the
other policies. Verify the recorded `method_config.fusion_weight` in each
Z-Cache record. Keep conditioning, model content, seed, resolution, steps and
runtime fixed, and check initial-latent hashes across runs. Separate invocations
do not share a prepared latent in memory; the seed alone is insufficient evidence
that their inputs match.

The public CLI uses first-order Taylor history and disables endpoint diagnostics.
The research API's endpoint observation/refresh remains restricted to canonical
first-order `linear` fusion at N=6 or N=8 with the block-feature backend. These
examples do not make a claim about experimental higher-order paths. Policy names are not observed quality or speed rankings;
GPU policy comparisons remain unvalidated in this release.

## Check the output

A completed comparison writes:

```text
experiments/runs/smoke-n6-n8/
  manifest.json
  samples.jsonl
  summary.json
  SHA256SUMS
  images/
    full.png
    taylorseer-n6.png
    zcache-n6.png
    taylorseer-n8.png
    zcache-n8.png
```

Check that `summary.json` has `status: "complete"` and `completed_arms: 5`.
The records must agree on the initial-latent hash, model identity and input
settings. Inspect all five 1024 × 1024 images and verify their recorded hashes.

| Arm | Expected primary FULL calls |
| --- | ---: |
| Full | 50 |
| TaylorSeer N=6 | 10 |
| Z-Cache N=6 | 10 |
| TaylorSeer N=8 | 8 |
| Z-Cache N=8 | 8 |

Base and Z-Cache must share the primary schedule at each N. Full and Base have
zero replay steps; Z-Cache records the actual closed windows and replay steps.
Each arm's scheduler calls must equal 50 plus its recorded replay steps.
These counts distinguish FULL computation from additional cached replay work.
The records also include final-latent hashes, hook counts and separate inference
and decoding times. Cold-run times can include compilation and are not warmed
latency measurements.

## Validation scope

Run the CPU suite and build from the FLUX project directory:

```bash
uv run --no-sync pytest
uv build
```

CPU tests and a dry run do not establish GPU generation. Source parity requires
the packaged and frozen implementations to run with the same environment,
model, inputs and initial latent; see the
[reproducibility procedure](../docs/reproducibility.md).

For an earlier linear configuration, 10 FLUX same-environment A100 comparisons
matched the frozen implementation. Six
selected historical images failed exact reproduction; a controlled diagnostic
isolated optional Apex T5 RMSNorm differences. That diagnosis did not provide a
passing historical rerun. A later 0.3.0 four-policy run completed 56 of 2,200
planned images before GPU memory exhaustion stopped all four workers. The
quality evaluation did not run. Version 0.3.1 clears cached tensors when their
hooks are removed. Follow the [repeated-generation procedure](../docs/reproducibility.md#repeated-generation-memory-check)
to evaluate this change on CUDA.
