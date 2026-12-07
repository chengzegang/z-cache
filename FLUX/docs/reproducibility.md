# FLUX reproducibility

Run every command from the FLUX project directory containing `pyproject.toml`.
The [experiment guide](../experiments/README.md) provides complete commands;
this document describes the algorithm and acceptance checks. Store local run
artifacts in `experiments/runs/` and validation reports in
`experiments/validation/`, both relative to the project directory and ignored
by source packaging.

## FLUX canonical configuration

The default public `zcache` configuration uses the TaylorSeer block-feature
backend with `max_order=1`, `fusion_weight="linear"`, and endpoint diagnostics off.
Both public commands also accept `--fusion-weight remainder-ratio`,
`--fusion-weight variance-optimal` and `--fusion-weight jet-smoothstep`; the
selected policy reaches each Z-Cache arm and is recorded with its configuration.
Full and TaylorSeer do not perform past/future feature fusion. Public commands
keep first-order Taylor history and endpoint diagnostics off for every policy.
The research API's endpoint observation/refresh remains restricted to the
canonical first-order `linear` configuration at N=6 or N=8 with the
block-feature backend.
It operates on the 95 feature sites of the supported FLUX architecture. The
public `taylorseer` mode uses the same primary schedule without Z-Cache replay.

Logical step indices increase from 0. Steps 0, 1 and 2 are full-computation
warmup anchors. Subsequent anchors occur at `2 + k * N` while inside the step
range. By default the predictor finishes a partial window. In `sample` and
`compare`, `--force-final-full` changes a predicted last primary step to FULL
for both TaylorSeer and Z-Cache. The step count stays fixed. A natural terminal
anchor keeps its reason and schedule digest. A forced anchor closes a replay
window only when at least one cached step lies between the anchors.
`--no-force-final-full` selects the default. Each arm records the selected
policy in `method_config.force_final_full` and the effective schedule in its
receipt. In the Python API, set `MethodConfig(..., force_final_full=True)`.
For fixed-interval research methods with a REUSE action, forcing the last step
also promotes REUSE to FULL. A threshold policy with a natural last FULL keeps
its trace. An explicit frozen trace ending in PREDICT or REUSE conflicts with
the setting.

For a closed window with full anchors `a` and `b`, Z-Cache restores the latent
saved after step `a` and replays steps `a + 1` through `b`, including the closing
step. Under the default `linear` policy, future-feature weight is
`(j - a) / (b - a)` at replay step `j`; the other policies change this weight
without changing the primary schedule or replay boundaries. The closing feature is reused, the post-closing latent is committed, and Taylor
history is reconciled with the replayed state. The future full computation is
not repeated in the canonical path.

## FLUX environment and model identity

Use the pinned Python/runtime configuration in
[`pyproject.toml`](../pyproject.toml) and [`uv.lock`](../uv.lock). Runtime identity checks are deliberate: changes in hooks, scheduler
behavior or floating-point execution can change results. Test a new environment
explicitly before broadening compatibility claims.

The default model is `black-forest-labs/FLUX.1-dev` at revision
`3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`. A local directory is accepted without
author-specific manifests. Keep a copy of its file inventory and hashes when
comparing experiments; naming a directory does not prove that its weights
match the default revision. Use the same snapshot for every comparison arm.

Source provenance is recorded in
[`SOURCE_MANIFEST.json`](../SOURCE_MANIFEST.json): full source-stage
identifier, source commit and per-file hashes. Those hashes describe the
imported baseline, not a claim that every file in a later release is unchanged.
Release checksums identify the delivered files.

## FLUX CPU verification

```bash
uv sync --frozen --python 3.12.3 --extra dev
uv run --no-sync pytest
uv build
```

For an installation check, create a clean Python 3.12.3 virtual environment,
install the built wheel and its development dependencies, and run the tests
from a separate temporary directory with `PYTHONPATH` unset. Confirm that
`zcache_flux.__file__` resolves inside the installed environment. This catches
accidental dependencies on a parent research workspace.

The CPU suite checks N=6/N=8 schedules, consecutive full anchors, partial tails,
Taylor updates, cache transactions, replay boundaries and artifact contracts.
GPU-dependent optional tests must be reported separately when skipped. Passing
CPU tests does not establish that a model has been loaded or an image generated.

## FLUX single-GPU smoke and parity checks

Run `uv run --no-sync zcache compare --n 6 8 --fusion-weight linear` using one prompt, one seed, 50 steps and the default
resolution. Five image records are expected: Full50, Base-N6, Z-N6, Base-N8 and
Z-N8.

Check all of the following:

- Every arm has the same initial-latent hash and preparation settings.
- Base and +Z share the same primary schedule at each N.
- Primary full-transformer counts are 50, 10, 10, 8 and 8 respectively.
- Base arms have no Z replay; Z arms record the closed-window replay operations.
- Outputs are finite, images decode at the requested dimensions, and recorded
  checksums match files on disk.
- A second generation in the same process is not affected by hooks or state
  left by the preceding arm.

For source parity, execute the frozen baseline and the packaged implementation
on the same GPU, runtime, model, prompt and initial latent. Compare schedules,
counts, final-latent hashes and image hashes. Investigate differences before
accepting parity; a matching seed alone is insufficient evidence.

Record CPU installation, GPU runtime availability, model access, generation and
source parity as separate outcomes. A missing model, incompatible driver or
failed generation is not a successful smoke test. Keep validation reports and
generated images outside the source distribution.

### Prior-release FLUX result

An earlier packaged FLUX implementation with linear fusion passed all 10
same-environment A100 source comparisons: two prompts, each with Full50, Base-N6, Z-N6, Base-N8 and
Z-N8. The recorded initial/final latent hashes, complete schedules, reflected
windows and execution counters matched the frozen source. PNGs were independently
checked for pixel equality; latent tensors were not retained for a separate
file-based rehash.

Six selected historical-image comparisons failed exact reproduction despite
matching initial-latent hashes. The difference was in decoded RGB pixels,
not just PNG metadata. A subsequent controlled diagnostic isolated the optional
Apex `FusedRMSNorm` path in T5: the historical environment selected Apex while
the new one used native `T5LayerNorm`. The same-package-version check had not
captured this optional component. Exact historical-image reproduction remains
failed until a complete matched rerun passes; the encoder diagnosis is separate
evidence. The new four-policy public interface has CPU and package validation
scope, not a new GPU parity result. Test each selected policy with matched
inputs and its own recorded configuration before making source-parity claims;
prior linear results do not validate the nonlinear policies.

## Repeated-generation memory check

The 0.3.0 four-policy run stopped after 56 of 2,200 images with a CUDA
out-of-memory error on each worker. In a CPU lifetime probe, uninstalled hooks
kept feature factors alive until cyclic garbage collection. FLUX 0.3.1 drops
these references during cleanup and unregisters each bank on setup and
sampling failures. This addresses one observed cause of retained memory.

To check device memory, reuse one loaded pipeline for two consecutive prompts.
For each prompt, run Full once, TaylorSeer at N=6 and N=8, and Z-Cache with all
four policies at both intervals (11 images per prompt). Use identical prepared
inputs for a prompt's comparisons. Record synchronized CUDA allocated,
reserved and peak allocated bytes for each arm and after discarding its
generation outputs. Keep allocator settings and all input and runtime
identities fixed. Compare initial and final latent hashes, decoded RGB hashes,
FULL counts and replay counts against matching earlier records. The first
22 images form a bounded GPU check. Quality metrics require a completed
evaluation with the specified sample count.
