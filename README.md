# Z-Cache

Z-Cache refines cached diffusion features using past and future
full-computation anchors. Choose an independent model project below.

| Project | Implementation | Experiment guide |
| --- | --- | --- |
| [DiT](DiT/README.md) | DiT-XL/2: Full, TaylorSeer and Z-Cache with selectable fusion. | [DiT experiments](DiT/experiments/README.md) |
| [FLUX](FLUX/README.md) | FLUX.1-dev: Full, TaylorSeer and Z-Cache with selectable fusion. | [FLUX experiments](FLUX/experiments/README.md) |
| [HunyuanVideo](HunyuanVideo/README.md) | Original 13B native Z-Cache sampler with four fusion policies. | [A100 setup and video example](HunyuanVideo/experiments/gpu-smoke/README.md) |

## Distribution terms

Each backend has its own license and third-party notices. Model weights are obtained separately under their respective upstream terms. This collection is maintained as a complete research source snapshot. When distributing a backend, use its own source package, matching wheel and notices.

| Project | Terms for the supplied implementation |
| --- | --- |
| [FLUX](FLUX/THIRD_PARTY_NOTICES.md) | The combined program is distributed under GPLv3. Preserve the accompanying MIT and Apache-2.0 notices. Make the exact corresponding source available alongside the wheel. FLUX.1 model weights are acquired separately. |
| [DiT](DiT/THIRD_PARTY_NOTICES.md) | The Meta DiT components may be used and shared for noncommercial purposes under CC BY-NC 4.0, with attribution. The Taylor helpers trace to a GPLv3 upstream. The available terms do not establish permission to redistribute this integrated backend as a whole. |
| [HunyuanVideo](HunyuanVideo/THIRD_PARTY_NOTICES.md) | Powered by Tencent Hunyuan. The Tencent Hunyuan Community License allows distribution of the native inference code only within its defined territory, which excludes the European Union, the United Kingdom and South Korea. The Taylor helpers trace to a GPLv3 upstream. Permission to distribute the combined video backend worldwide has not been established. |

## Sampling options

All three projects accept `--fusion-weight`. The default is `linear`. Other
choices are `remainder-ratio`, `variance-optimal` and `jet-smoothstep`.
The FLUX and DiT guides include paired Full, TaylorSeer and Z-Cache commands.
The video guide uses the original 13B text-to-video sampler.

FLUX and DiT accept `--force-final-full` on both `sample` and `compare`.
Omitting it or specifying `--no-force-final-full` uses each sampler's
original schedule. On FLUX, an unfinished cache window normally ends on
the predictor. On DiT, the default Z-Cache schedule makes step 0 a full
anchor only when the cache interval lands there. For example, with 50
steps it lands there at N=7 and uses a prediction at N=5 or N=6.
The original DiT TaylorSeer baseline stops after step 1. Forcing a full
last step includes step 0 in that baseline.

DiT also accepts `--zcache-schedule april-2025` for the early Z-Cache
schedule. With `--steps 50 --n 7`, it runs eight full forwards, 41 Taylor
predictions and five dual-anchor fusion calls. The same block-count convention
used for the default schedule gives 3.81816 T for this trajectory.

Install from the chosen model directory. FLUX and DiT use Python 3.12.3.
The HunyuanVideo CPU environment uses Python 3.10.20. Each project includes
its own dependency lock, instructions for obtaining weights and experiment
commands. Start with the documented `--dry-run` to inspect the sampling
configuration before loading a model.

Source collection 0.6.4 contains FLUX 0.3.4, DiT 0.2.3 and HunyuanVideo 0.2.1. These revisions update the licensing and packaging records while preserving the sampling implementations.
FLUX 0.3.1 releases cached features when a generation finishes or a setup or
sampling operation raises an exception. See the
[repeated-generation check](FLUX/docs/reproducibility.md#repeated-generation-memory-check)
for the two-prompt GPU procedure.

## GPU checks for release 0.6.1 on an A100 80 GB

| Model | Observed result |
| --- | --- |
| DiT-XL/2 | Full, TaylorSeer and Z-Cache each produced a 256 × 256 RGB image from the same initial noise at seed 0, class 207, 50 steps and N=6. Z-Cache performed 10 full calls and 36 replay calls. |
| FLUX.1-dev | One pipeline generated 22 images from two prompts. For each of the 11 configurations, live CUDA allocation after the second prompt matched the first. All 15 comparable final latents matched the prior run byte for byte. The decoded RGB matched for 14 of the 15 images. |
| HunyuanVideo 13B | The public sampler generated a 640 × 480 video with 65 frames at 24 fps using `--cpu-offload`, 50 steps, first-order linear fusion and seed 0. The full-residency run exhausted GPU memory. The [GPU guide](HunyuanVideo/experiments/gpu-smoke/README.md) includes the tested dependency versions and model preparation commands. |

The single FLUX RGB difference occurred at seed 4, N=6 and
`remainder-ratio`. Both package versions decoded the saved latent to the
candidate RGB with ample GPU memory. Two controlled decodes with 2 GiB
available reproduced the archived RGB exactly. The largest change in an
8-bit channel was one level. The historical run did not record how much
memory was available to the VAE at that point.

Each model ships its own notices. Read the
[FLUX](FLUX/THIRD_PARTY_NOTICES.md), [DiT](DiT/THIRD_PARTY_NOTICES.md) or
[HunyuanVideo](HunyuanVideo/THIRD_PARTY_NOTICES.md) terms before redistribution.
The HunyuanVideo notice documents the unresolved license scope for its
TaylorSeer-derived functions.
