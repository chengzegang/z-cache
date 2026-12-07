# Z-Cache for original HunyuanVideo

**Powered by Tencent Hunyuan**

This independent package contains the recovered **original 13B HunyuanVideo
text-to-video** implementation and a small `legacy-zcache` runner. It retains
the native sampling schedule and tail handling, with selectable past/future
feature fusion. Package 0.2.0 replaced the recovered logarithmic rule with four
policies and defaults to `linear`. The `legacy-zcache` method name identifies
the native sampler; it does not select the old logarithmic rule.
This is **not HunyuanVideo-1.5**, and it does not provide Full/Base comparison modes.

**GPU execution of this packaged backend has not been validated.** CPU tests
cover the wrapper, paths, observations and source closure. They do not prove
that the model loads, that a video has been generated, or that paper results
are reproduced.

Version 0.2.1 updates attribution and packaging. The sampling logic and
tests match 0.2.0. File headers identify changes made to imported source.
The complete distribution includes Tencent code subject to geographic restrictions and Taylor routines with separate upstream terms.
Worldwide redistribution is on hold. See [the license and source history](THIRD_PARTY_NOTICES.md).

This directory is a standalone Python project. Run every command below from
this directory; no parent project or sibling model package is required. Project
configuration lives in `pyproject.toml`, and `uv.lock` locks the CPU interface
and development dependencies. Run settings are supplied as CLI arguments and
saved in each run's generated `config.json` receipt.

```text
HunyuanVideo/
  pyproject.toml                 # Package and CPU development configuration
  uv.lock                        # CPU interface/development dependency lock
  requirements-reference.txt    # Unvalidated GPU installation reference
  src/                           # Native backend and public runner
  tests/
  models/prepared-checkpoints/   # Optional local model location; ignored
  experiments/
    README.md                    # Experiment entry guide
    runs/                        # Generated runs; ignored
    validation/                  # Local validation evidence; ignored
```

Use the [experiment entry guide](experiments/README.md) for the install,
dry-run and single-video workflow. Model snapshots and generated runs are
local assets, not files shipped with this source package.

## Installation and configuration inspection

Use a separate Python 3.10 or 3.11 environment; the recovered upstream guide
specified Python 3.10.9. Install the CPU interface and tests first:

```bash
uv sync --frozen --python 3.10.20 --extra dev
.venv/bin/zcache-hunyuanvideo --help
.venv/bin/python -m pytest
.venv/bin/zcache-hunyuanvideo sample \
  --model-root models/prepared-checkpoints --fusion-weight linear \
  --prompt 'A cat walks on the grass, realistic style.' --dry-run
```

Help and dry runs use only the standard library, never import Torch, and never
read model weights. Dry runs report configuration, not observed execution counts.
The example model directory may therefore be absent during a dry run.

The included `uv.lock` pins only the CPU interface and development tools.
It contains no tested GPU environment. `requirements-reference.txt` is an
**unvalidated reference**, not a runtime lock.
The recovered README used PyTorch 2.4.0, torchvision 0.19.0, torchaudio 2.4.0,
CUDA 11.8/12.4 and FlashAttention 2.6.3. Other dependency pins in that file are
installation candidates that still need compatibility checks. For example, in
a separate Linux/CUDA development environment:

```bash
uv pip install --python .venv/bin/python torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements-reference.txt
uv pip install --python .venv/bin/python ninja
uv pip install --python .venv/bin/python flash-attn==2.6.3 --no-build-isolation
```

After installing these optional GPU packages, use the `.venv/bin/` commands
shown here. Running `uv sync` again selects the CPU lock and can remove manually
installed GPU dependencies.

FlashAttention requires a compatible CUDA toolkit/compiler. No GPU environment
or wheel build is promised by these reference commands. The original model is
large; an 80 GB NVIDIA GPU is the upstream reference target. The optional
`--cpu-offload` uses the legacy sequential offload path and also needs validation.

## Native checkpoint layout

Prepare the original-format checkpoints according to the
[official checkpoint guide](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/ckpts/README.md),
pinned to `4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e` (verified 2026-11-01).
This is a documentation reference, not the upstream revision of the recovered
backend source:

```text
models/prepared-checkpoints/
  hunyuan-video-t2v-720p/
    transformers/mp_rank_00_model_states.pt
    vae/config.json
    vae/pytorch_model.pt
  text_encoder/      # Preprocessed Llama language model + tokenizer
  text_encoder_2/    # CLIP-L text model + tokenizer
```

The language model comes from the Xtuner LLaVA/Llama source described by the
official guide; preprocess its language-model component before use. The retained
`hyvideo/utils/preprocess_text_encoder_tokenizer_utils.py` provides the original
conversion helper. `text_encoder_2` uses OpenAI CLIP ViT-L/14. Each model retains
its own weight license. This is not the layout of a Diffusers conversion or
HunyuanVideo-1.5. No weights, benchmark videos or private operational files are
included in this package.

The runner checks nonempty native transformer/VAE files, encoder configurations,
tokenizer files and all encoder shards named by an index. The CLIP directory
must contain `vocab.json` and `merges.txt` for the native slow tokenizer. To use
the retained conversion helper on an already downloaded LLaVA snapshot:

```bash
.venv/bin/python -m hyvideo.utils.preprocess_text_encoder_tokenizer_utils \
  --input_dir /path/to/llava-llama-3-8b-v1_1-transformers \
  --output_dir models/prepared-checkpoints/text_encoder
```

The original helper loads its model on CUDA device 0. Its conversion has not
been GPU-validated in this package either.

The public runner accepts one `--model-root`, binds `MODEL_BASE` **before**
importing `hyvideo`, and explicitly selects the transformer checkpoint. Loading
is offline. Do not import `hyvideo` with a different model root in the same
process; use a fresh command for a different root.

## Fusion policies

Choose `--fusion-weight` from `linear` (the default), `remainder-ratio`,
`variance-optimal` or `jet-smoothstep`. At first order, these definitions match
DiT and the canonical first-order FLUX policies. For `--max-order 2`, the
definitions follow DiT's order-aware policies: `jet-smoothstep` is quintic,
while it is cubic at first order. This does not claim equivalence to every
experimental higher-order FLUX path.

The policies are supplied locally without importing another model package.
The selected policy applies at both native feature-merge sites and is recorded
with each run's configuration. It does not change the native schedule or the
Taylor order selected by `--max-order`.

The recovered logarithmic rule is no longer a selectable policy. This is an
intentional change to fusion arithmetic, so previous logarithmic outputs are
not an expected numerical-parity target. Policy names do not establish a
quality or speed ranking; GPU generation and policy comparisons remain
unvalidated. The [experiment guide](experiments/README.md) includes controlled
per-policy commands.

## Generate one video

After independently validating your CUDA environment and model layout:

```bash
.venv/bin/zcache-hunyuanvideo sample \
  --method legacy-zcache --fusion-weight linear \
  --model-root models/prepared-checkpoints \
  --prompt 'A cat walks on the grass, realistic style.' \
  --seed 0 --steps 50 --warmup 3 --forecast-steps 6 \
  --max-order 1 --height 480 --width 640 --frames 65 --fps 24 \
  --output experiments/runs/linear-001
```

Only a previously absent output directory is accepted. Defaults are BF16
transformer, FP16 VAE, embedded guidance 6, CFG scale 1, reversed flow with
shift 7, first-order Taylor history, `invert_steps=0`, and **linear** fusion.
The public wrapper exposes the four fusion policies above. It does not expose
the ignored historical `sin_weight` switch, an arbitrary scalar merge weight,
FP8, distributed inference, FLOPs measurement or
the stateful legacy latency loop. `test_latency` and `test_flops` are always off.
Changing those settings is outside this public interface.

Successful output contains `video.mp4`, `config.json`, `model-inventory.json`,
`execution.json`, `summary.json` and `SHA256SUMS`. Observations count actual
transformer forwards, scheduler calls and `_predict_latents` calls, with cache
state at each observed call. They are **not** estimated schedules or evidence
of historical latent parity. Failed runs retain a failed receipt and partial observations.
The model inventory hashes JSON configuration files and records weight sizes;
it does not attest model-weight bytes or a historical model revision.

Timing covers one cold `predict` call, including text preparation, denoising
and VAE decoding. It is not a warmed latency benchmark. Video hashing and
encoding are outside that interval. No acceleration or quality claim is made
from this wrapper alone.

## Source, modifications and licenses

[`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) records the recovered import
commit/tree, original hashes, packaged hashes and release changes. The exact
original upstream revision is unknown. Version 0.2.0 added the four-policy
fusion interface, propagated it through native inference, and replaced both
logarithmic merge sites. It retains the native schedule and tail handling and
continues to defer the optional `calflops` import. These source changes must be
distinguished from the recovered baseline; the sampling math is not unchanged.
CPU policy and interface checks do not establish GPU generation or numerical
parity with the recovered implementation.

The native Tencent code is subject to the [Tencent Hunyuan Community License](LICENSE.txt).
Its territory excludes the European Union, United Kingdom and South Korea.
The new `src/zcache_hunyuanvideo/` wrapper and tests carry
[MIT terms](LICENSES/MIT-wrapper.txt). Preserve the source-level notices,
[distribution notice](Notice) and applicable license texts. The two
Taylor prediction functions trace to the research DiT implementation and
the public TaylorSeer-DiT project with its root GPLv3. The accompanying
[source history](THIRD_PARTY_NOTICES.md) explains why the combination
has not been cleared for worldwide public redistribution.
