# Z-Cache for FLUX

Z-Cache refines cached diffusion features using past and future full-computation
anchors. This Python package provides a compact FLUX.1-dev implementation with
three public inference modes:

| Mode | Behavior |
| --- | --- |
| `full` | Run the full transformer at every denoising step. |
| `taylorseer` | Predict intermediate block features with first-order Taylor history. |
| `zcache` | Fuse past/future features with the selected policy and replay each closed window; defaults to `linear`. |

The implementation uses installed Hugging Face Diffusers components. The public
entry points support FLUX.1-dev; additional internal experimental branches are
not part of the supported interface.

## Installation

Run every command in this guide from the `FLUX/` project directory, which
contains `pyproject.toml`. This directory is self-contained: installation,
configuration, model preparation, experiments and validation need no files
from the repository root or another model project.

Use Python **3.12.3** and [uv](https://docs.astral.sh/uv/). CPU development and
command inspection do not install PyTorch or download model weights:

```bash
uv sync --frozen --python 3.12.3 --extra dev
uv run --no-sync zcache --help
uv run --no-sync pytest
```

For generation on an NVIDIA GPU:

```bash
uv sync --frozen --python 3.12.3 --extra runtime --extra dev
```

The commands below use `--no-sync` to preserve the dependency set selected by
the preceding `uv sync` command.

The GPU environment is pinned to PyTorch 2.11.0 with CUDA 12.9, Diffusers 0.39.0,
Transformers 5.6.0, Accelerate 1.13.0 and NumPy 1.26.4. The project config selects
the CUDA 12.9 PyTorch wheel index. Runtime checks reject mismatched versions;
other environments are not claimed as supported. The reference execution target
is an NVIDIA A100 with 80 GB of memory. Model loading and cached features require
substantial GPU memory; this release does not provide quantization or CPU offload.

## Model preparation

Obtain access to [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
under its model license and authenticate with the standard Hugging Face tools.
Do not put tokens in source files or command examples. By default, generation
loads this model at revision:

```text
3de623fc3c33e44ffbe2bad470d0f45bccf2eb21
```

A complete Diffusers snapshot can instead be supplied with
`--model ./models/FLUX.1-dev --local-files-only`. The directory must contain its model index,
transformer, VAE, scheduler, both text encoders and both tokenizers. Weights are
not included in this code release. See [third-party notices](THIRD_PARTY_NOTICES.md)
for the separation between code and model licenses.

## Project configuration and experiments

Environment dependencies and their resolution are stored in
[`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock). Set inference options
through the CLI; each real run records its effective configuration in
`manifest.json`. The CLI does not consume a separate configuration JSON file.

The [experiment guide](experiments/README.md) gives a complete dry-run and
five-arm smoke comparison. Keep local model snapshots in `models/`, run outputs
in `experiments/runs/`, and validation reports in `experiments/validation/`.
These generated directories are ignored and are not part of the source package.
All relative paths in the commands below are relative to this project directory.

## Generate an image

```bash
uv run --no-sync zcache sample \
  --method zcache --n 6 --fusion-weight linear \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --output experiments/runs/zcache-n6
```

Use `--method full` or `--method taylorseer` for the reference and base method.
Defaults are 50 denoising steps, a 1024 × 1024 image, BF16, guidance scale 3.5,
maximum text sequence length 512, and seed 0. The Z-Cache configuration uses
first-order Taylor history and defaults to `linear` fusion. Endpoint diagnostics
are disabled in the public CLI.

Inspect the effective configuration and schedules without a model or GPU:

```bash
uv run --no-sync zcache sample \
  --method zcache --n 6 --fusion-weight linear \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --output experiments/runs/dry-run --dry-run
```

## Select a fusion policy

Both `sample` and `compare` accept `--fusion-weight` with one of `linear`
(the default), `remainder-ratio`, `variance-optimal` or `jet-smoothstep`.
The policy changes past/future feature fusion in Z-Cache. Full and TaylorSeer
perform no such fusion. All public modes retain first-order Taylor history
where applicable; this interface does not select higher Taylor orders.

For example, inspect a nondefault policy from this FLUX project directory:

```bash
uv run --no-sync zcache sample \
  --method zcache --n 6 --fusion-weight variance-optimal \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --dry-run
```

Endpoint diagnostics remain off in this interface. The research API's endpoint
observation/refresh modes remain restricted to canonical first-order TaylorSeer+Z
at N=6 or N=8, with the block-feature backend and `linear` fusion. The new policy
choices do not broaden that restriction.
The name `variance-optimal` identifies a weighting rule, not a measured quality
or speed ranking. See the [experiment guide](experiments/README.md) for a
matched policy comparison procedure.

## Compare Full, Base and Z-Cache

```bash
uv run --no-sync zcache compare \
  --n 6 8 --fusion-weight linear \
  --prompt "A small wooden cabin beside a quiet lake at sunrise." \
  --output experiments/runs/comparison
```

This runs Full once and TaylorSeer/TaylorSeer+Z at each requested interval.
One invocation selects one fusion policy for every Z-Cache arm. To evaluate
another policy, change `--fusion-weight` and use a new output directory.
All arms use the same prepared prompt conditioning and initial latent. At 50
steps, the default primary FULL counts are 50 for Full, 10 for N=6 and 8 for
N=8. Both commands accept `--force-final-full` to run full computation on a
predicted last step. At N=6 this gives 11 primary FULL steps and closes a final
Z-Cache replay window from step 44 to 49. `--no-force-final-full` selects the
default schedule. An existing last FULL anchor keeps its original decision.

Each command requires a new output directory. Runs save images, effective
settings, model/runtime identity, schedules, execution counts, initial/final
latent hashes, image hashes and checksums. Generation and decoding timings are
reported separately. These first-run measurements can include compilation and
are **not a warmed latency benchmark**.

See [reproducibility](docs/reproducibility.md) for algorithm boundaries,
validation procedures and interpretation of results. A successful smoke run
does not reproduce the complete paper evaluation or establish a quality or
speed advantage for every prompt.

## Validation boundary

Before the mode-label and directory-layout update, the packaged implementation
matched the frozen implementation on an A100 in
all 10 same-environment comparisons: two prompts, each with Full and
Base/+Z at N=6 and N=8. Recorded latent hashes, schedules and execution counts
matched; generated PNGs were independently checked for pixel equality.

Exact reproduction of the six selected historical images failed. A controlled
diagnostic isolated the optional Apex `FusedRMSNorm` selection in the T5 text
encoder: the new environment lacked Apex and used native `T5LayerNorm`. The
historical six-image check remains failed; this diagnosis is not an accepted
rerun. Apex is not installed by the current runtime extra.

With FLUX 0.3.0, a four-policy GPU quality run produced 56 of 2,200 planned
images before all four workers exhausted device memory. Four prompts have
complete comparisons. The run did not reach quality evaluation.

FLUX 0.3.1 releases cached feature tensors and policy inputs when their hooks
are removed. CPU regression tests check cleanup after setup errors and
sampling failures. A repeated-generation GPU check is required to establish
whether the fix resolves the observed memory exhaustion. See the
[reproducibility guide](docs/reproducibility.md) for the verification procedure.

## Development and provenance

```bash
uv run --no-sync pytest
uv build
```

[`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) identifies the frozen source
snapshot and the hashes of the extracted source/test files. The public CLI and
packaging layer are maintained separately from that algorithm snapshot. Tests
cover schedule construction, Taylor factors, hook transactions, closed-window
replay, endpoint handling and artifact contracts.

Z-Cache for FLUX is distributed as a combined work under the GNU General
Public License, version 3. The source distribution includes the complete
Python implementation, build configuration, dependency lock, tests and
documentation. Distribute the matching `zcache_flux-0.3.4.tar.gz` alongside
the wheel with equivalent access. The project contributions and Apache-licensed
adaptations retain their respective notices. The model weights are obtained
separately under the terms of the selected model revision.
[GPLv3 text](LICENSE) · [Source attribution and component notices](THIRD_PARTY_NOTICES.md)
