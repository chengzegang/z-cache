# DiT for Z-Cache

This standalone project packages the preserved DiT-XL/2 inference implementation
with a small single-device interface. It supports Full DDIM, past-only
TaylorSeer, and Z-Cache with four selectable fusion policies. The default is
the paper's explicit `linear` fusion.
It does not train models or run an ImageNet/FID campaign.

All commands below run from this project's `DiT/` directory. The directory can
be copied and installed independently; no parent repository or sibling project
is required. Package version 0.2.3 accompanies source candidate 0.6.4. The public
fusion-policy selection has no new GPU acceptance or numerical-parity claim.

```text
DiT/
├── pyproject.toml        # Package and dependency configuration
├── uv.lock              # Candidate dependency resolution
├── src/zcache_dit/       # Samplers, model and public CLI
├── tests/               # CPU contracts and CLI checks
├── experiments/         # Reproduction commands and local run directories
└── models/              # User-supplied weights; ignored and not distributed
```

## Install

Use a separate Python 3.12 environment for this backend. The runtime extra
pins candidate versions for new validation; it is **not a recovered historical
lockfile**. The included `uv.lock` resolves this candidate dependency closure;
it does not establish historical numerical parity. CPU contract tests do not
establish successful GPU generation.

```bash
uv sync --frozen --python 3.12.3 --extra dev
uv run --no-sync zcache-dit --help
# Add the separately pinned CUDA runtime for model generation:
uv sync --frozen --python 3.12.3 --extra runtime --extra dev
```

The candidate runtime is PyTorch 2.11.0 / torchvision 0.26.0, Diffusers 0.39.0,
timm 1.0.27, NumPy 1.26.4 and Pillow 11.3.0. Actual versions, CUDA, device,
driver data, and TF32/compile settings are saved with each run.

## Checkpoints

Obtain the official [DiT-XL/2 256 checkpoint](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt)
separately. Its recorded reference SHA-256 is
`9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521`.
Custom checkpoints must have the same XL/2 architecture. The CLI hashes the
actual file and loads it with `weights_only=True`; weights are not distributed
in this package.

Use `models/DiT-XL-2-256x256.pt` for the examples below. Create `models/`
when preparing your local checkpoint; it is ignored and absent from source
packages.

The default VAE is `stabilityai/sd-vae-ft-ema`, revision
`f04b2c4b98319346dad8c65879f680b1997b204a`. `--vae` also accepts a local
directory containing `config.json` and one `diffusion_pytorch_model.safetensors`
or `.bin` file. The resolved VAE revision and hashes of the loaded config and
weights are recorded. Local directories use content hashes as their identity.
For an offline run, prepare the VAE separately under `models/sd-vae-ft-ema/`
and pass `--vae models/sd-vae-ft-ema`.

## Run

```bash
uv run --no-sync zcache-dit sample \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --method zcache --classes 207 --output experiments/runs/zcache-001
uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --classes 207,360 --n 6 --output experiments/runs/paired-n6-001
uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --output experiments/runs/planned --dry-run
```

Choose a different policy for the Z-Cache arm with `--fusion-weight`:

```bash
uv run --no-sync zcache-dit compare \
  --checkpoint models/DiT-XL-2-256x256.pt \
  --classes 207 --n 6 --fusion-weight remainder-ratio \
  --output experiments/runs/paired-n6-remainder-ratio
```

Run generation commands after installing the runtime extra. `--no-sync`
preserves that selected dependency set. The [experiment guide](experiments/README.md)
provides CPU checks, N=6/N=8 commands, local-model usage and receipt checks.
`--n` accepts one integer per invocation. Configuration consists of
[`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) and the explicit CLI
arguments; there is no separate experiment-config loader.

`--help` and `--dry-run` require only Python. They load no model, do not import
Torch, and write no output. Real runs refuse an existing output directory.
A failed attempt keeps `FAILED.json` and completed artifacts for inspection.

Defaults: DiT-XL/2, image size 256, 50 configured denoising steps, CFG 1.5,
N=6, Taylor order 1, `linear` fusion, one warmup step, seed 0, FP32 with TF32 enabled.
The default Z-Cache schedule is `standard`.
Class IDs are ImageNet IDs in `[0, 999]`. The implementation allocates a
28-layer cache, so this interface deliberately supports only XL/2. Use the
appropriate 512 checkpoint when selecting `--image-size 512`.

`compare` loads the model and VAE once and runs `full`, `taylorseer`, and
`zcache` with cloned copies of the same initial noise and labels. Each method
records actual FULL, primary, future-anchor probe and replay calls, final
latent hashes, PNG hashes, and per-call events. Inputs, model identities,
installed source hashes, and runtime versions are stored alongside them.
Generation-plus-decode timing includes instrumentation and first-use
compilation; it is not a clean latency benchmark. `--eager` explicitly disables
the retained compiled Taylor helpers and records that choice.

## Historical April schedule

Choose `--zcache-schedule april-2025` to run the April 23, 2025 sampler
(commit `f050dde315277823d80acfcb60119c3e5a387f62`). To inspect the
50-step, N=7 configuration without weights, run:

```bash
uv run --no-sync zcache-dit compare --checkpoint models/DiT-XL-2-256x256.pt \
  --zcache-schedule april-2025 --steps 50 --n 7 \
  --output experiments/runs/april-n7 --dry-run
```

Remove `--dry-run` for inference, or use `sample` for the Z-Cache arm alone.
Full and TaylorSeer keep their usual samplers in a comparison. The April
Z-Cache arm uses fourth-order Taylor, zero explicit warmup steps, no
inversion, and a fixed 0.33 past-anchor weight. Omit `--fusion-weight`
with this schedule. Both schedules use N=6 when `--n` is omitted.

At 256×256, 50 steps and N=7, the April schedule starts with one full call
at step 49 and predicts at step 48. Its full evaluations are at 49, 43,
36, 29, 22, 15, 8 and 1. It ends at step 1. Counting 8 full calls, 41
ordinary predictions and 5 endpoint fusions gives **3.818159679488 T per
image** under the DiT-XL/2 block counter, a **6.216419×** FLOPs reduction
relative to 50 full evaluations. The dry run gives this estimate under
`schedule_estimate`; inference derives `block_flops_per_image` in the Z
arm's record from completed calls. The count includes both CFG branches
and excludes VAE decoding. The April code predates that counter. The
original run behind the paper's N=7 quality scores remains unidentified.

`--force-final-full` appends one full DDIM update at step 0 to the April
trajectory. With the settings above this gives 9 full calls and **4.292865 T**.

## Fusion policies

With the standard schedule, both `sample` and `compare` accept
`--fusion-weight {linear,remainder-ratio,variance-optimal,jet-smoothstep}`.
The selected policy changes only the `zcache` method's past/future feature
fusion. Full DDIM and past-only TaylorSeer do not use this weight; in a
comparison they remain the reference arms. The policy does not choose a new
schedule or change the sampler's terminal-step convention.

For this CLI's first-order Taylor history, let `u` be the normalized progress
between the DiT sampler's two anchors. The future-anchor weights are:

| Policy | Future-anchor weight at Taylor order 1 |
| --- | --- |
| `linear` | `u` |
| `remainder-ratio` | `u² / (u² + (1 − u)²)` |
| `variance-optimal` | `u⁴ / (u⁴ + (1 − u)⁴)` |
| `jet-smoothstep` | `3u² − 2u³` |

All four give weights 0 and 1 at the respective endpoints. The name
`variance-optimal` refers to the policy's local independent, unbiased-error
assumptions; it is not a measured quality guarantee. These formulas describe
the DiT CLI's fixed Taylor order 1, not a claim of equivalence to other
backends or higher-order implementations. Keep the selected policy with the
run's effective configuration and method receipts.

## Preserved sampler semantics

The standard samplers have different terminal-step behavior. At 50 steps
and N=6, direct execution of the preserved loop gives:

| Method | Primary calls | FULL calls | Replay calls | Total model calls |
|---|---:|---:|---:|---:|
| Full DDIM | 50 | 50 | 0 | 50 |
| Past-only TaylorSeer | 49 | 10 | 0 | 49 |
| Z-Cache | 50 | 10 | 36 | 86 |

TaylorSeer omits step zero; Z-Cache includes it for N=6. Z-Cache's 50 primary
calls include six future-anchor `p_sample` probes and 44 primary DDIM calls.
Its 36 replay calls include six endpoint updates. A FULL call is a transformer
evaluation, not a distinct generated image. Counts change with N and step
settings and are measured from execution rather than inferred from labels.

The optional flag `--force-final-full` makes the final logical step (0) a
FULL DDIM update for each cached method. With `--no-force-final-full` or
with the flag omitted, TaylorSeer ends at step 1. Z-Cache still executes
step 0 using its natural interval. At 50 configured steps, its default
terminal action is a prediction for N=5 and N=6 and a FULL for N=7.
Full DDIM executes all configured steps for either flag.

| At 50 steps | Default full calls | Full calls with `--force-final-full` |
|---|---:|---:|
| TaylorSeer N=6 | 10 | 11 |
| Z-Cache N=6 | 10 | 11 |
| TaylorSeer N=7 | 8 | 9 |
| Z-Cache N=7 | 9 | 9 |

For Z-Cache an existing terminal prediction becomes FULL in place. For
TaylorSeer forcing the terminal step adds one DDIM update. The flag never
adds a second FULL at a natural terminal anchor and leaves replay windows
unchanged. The dry-run plan and run summary record the requested setting.
Each method’s execution receipt records the observed step and execution type.

## Validation and provenance

```bash
uv sync --frozen --python 3.12.3 --extra dev
uv run --no-sync pytest
uv build
```

The CPU suite executes the actual sampler AST with fake tensor/model boundaries
and verifies primary/replay calls, FULL anchors, fusion weights and CLI behavior.
This verifies control flow; numerical and real-model GPU checks are separate.
The copied inference sources come from commit
`1c3948f5637da215a3675982da326cd679773b0a`; [`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) lists each
original hash, packaged hash, and release adaptations. Adaptations include
package-relative imports, explicit public fusion-policy selection and recorded
effective settings. The default `linear` rule retains its arithmetic; selecting
another rule changes the fusion weights while preserving the sampler schedule.

## License

The [MIT license](LICENSE) covers the project's release interface, execution
accounting and tests. Meta's DiT-derived code retains CC BY-NC 4.0. The model
uses two Taylor helpers traced to the TaylorSeer-DiT implementation, whose
repository supplied GPLv3 before the research import. The source history
contains no additional permission establishing that the integrated model and
these helpers may be distributed together under a single license. The package
metadata therefore lists the license texts without asserting a package-wide
license expression. [Third-party notices and file-level terms](THIRD_PARTY_NOTICES.md)

Weights, the VAE and installed runtime dependencies have their own terms.
