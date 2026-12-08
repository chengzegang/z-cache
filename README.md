<h1 align="center">Z-Cache: Accelerating Diffusion Transformers via Self-Reflection</h1>

<p align="center">
  Zegang Cheng, Zhikai Wang, Jiacheng Liu, Xiaobing Tu, Chang Zou, Junjie Chen,<br>
  Yue Ma, Zhiyuan Ma, Jinkui Ren, Likai Zou, Linfeng Zhang
</p>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/poster/156017"><img alt="NeurIPS 2026 poster" src="https://img.shields.io/badge/NeurIPS_2026-Poster-65448F"></a>
  <a href="https://arxiv.org/abs/2611.01846"><img alt="Paper on arXiv, 2611.01846" src="https://img.shields.io/badge/arXiv-2611.01846-B31B1B"></a>
  <a href="https://openreview.net/forum?id=18HPiP28RE"><img alt="Paper on OpenReview" src="https://img.shields.io/badge/OpenReview-Paper-356D99"></a>
</p>

**Z-Cache** improves feature caching for diffusion transformers. It first predicts intermediate features from the last full transformer step. When sampling reaches the next scheduled full step, Z-Cache uses both endpoints to correct those predictions and replays the intervening steps. This refines the sampling trajectory without adding full transformer evaluations.

[![Feature caching and Z-Cache side by side. Z-Cache first predicts forward, then uses both full-computation endpoints to refine the skipped steps and replay the window.](assets/z-cache-method.png)](https://arxiv.org/html/2611.01846v1#S3.F3)

*Figure 3 from Cheng et al., “Z-Cache” (2026), rendered as PNG. [Original figure](https://arxiv.org/html/2611.01846v1#S3.F3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Implementations

Each model has a standalone package, a dependency lock and instructions for obtaining weights. The repository contains the inference code for all three.

| Model | Task | Start here |
| --- | --- | --- |
| **FLUX.1-dev** | Text-to-image | [Installation and weights](FLUX/README.md) · [Compare Full, TaylorSeer and Z-Cache](FLUX/experiments/README.md) |
| **DiT-XL/2** | Class-conditional ImageNet generation | [Installation and weights](DiT/README.md) · [Run a 50-step comparison](DiT/experiments/README.md) |
| **HunyuanVideo 13B** | Text-to-video with the original sampler | [Installation and weights](HunyuanVideo/README.md) · [Generate a video on an A100](HunyuanVideo/experiments/gpu-smoke/README.md) |

## Quick start

From the repository root, use [uv](https://docs.astral.sh/uv/) to preview a FLUX sampling plan on CPU. You can run this example before downloading the model weights.

```bash
cd FLUX
uv sync --frozen --python 3.12.3
uv run --no-sync zcache sample --method zcache --prompt "A cabin by a lake" --dry-run
```

The command prints a 50-step, 1024 × 1024 sampling plan with cache interval `N=6` and linear fusion. To generate the image, follow the [FLUX runtime and checkpoint setup](FLUX/README.md#installation). DiT also uses Python 3.12.3. The HunyuanVideo CPU environment uses Python 3.10.20.

## Results from the paper

The paper compares TaylorSeer with and without Z-Cache at the same cache interval. These three rows show the quality change at about one-sixth of the FLOPs of full sampling. The last column compares Z-Cache FLOPs with full 50-step sampling.

| Model and benchmark | Cache interval | Metric | TaylorSeer | + Z-Cache | FLOPs speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| [DiT-XL/2 · ImageNet](https://arxiv.org/html/2611.01846v1#S4.T1) | 7 | FID ↓ | 3.60 | **3.25** | 6.22× |
| [FLUX.1-dev · DrawBench](https://arxiv.org/html/2611.01846v1#S4.T2) | 8 | LPIPS ↓ | 0.5190 | **0.4692** | 6.22× |
| [HunyuanVideo · VBench](https://arxiv.org/html/2611.01846v1#S4.T3) | 7 | VBench score ↑ | 79.09 | **79.60** | 6.20× |

For the FLUX row, the paper reports **2.93×** wall-clock speedup over full sampling. Replay adds some runtime to the **3.28×** TaylorSeer baseline at this setting. [Paper, Table 2](https://arxiv.org/html/2611.01846v1#S4.T2)

<details>
<summary><strong>Sampling controls and historical DiT schedule</strong></summary>

All three packages accept `--fusion-weight`. The default is `linear`. The other policies are `remainder-ratio`, `variance-optimal` and `jet-smoothstep`.

FLUX and DiT also accept `--force-final-full` on `sample` and `compare`. By default, FLUX ends an unfinished window on the predictor. Standard DiT Z-Cache makes a full call at step 0 when the cache interval lands there. At 50 steps this happens for N=7, while N=5 and N=6 predict at step 0. The original DiT TaylorSeer baseline stops after step 1.

DiT's optional [April 2025 schedule](DiT/README.md#historical-april-schedule) gives 8 full forwards, 41 Taylor predictions and 5 dual-anchor fusion calls at 50 steps and N=7, or **3.81816 T FLOPs/image** by block counting. Select it with `--zcache-schedule april-2025 --steps 50 --n 7`.

</details>

<details>
<summary><strong>Release checks on an A100 80 GB</strong></summary>

Source collection 0.6.4 contains FLUX 0.3.4, DiT 0.2.3 and HunyuanVideo 0.2.1. The following GPU runs were recorded for release 0.6.1.

| Model | Observed result |
| --- | --- |
| DiT-XL/2 | Full, TaylorSeer and Z-Cache each generated a 256 × 256 image from the same initial noise (seed 0, class 207, 50 steps, N=6). Z-Cache made 10 full calls and 36 replay calls. |
| FLUX.1-dev | One pipeline generated 22 images from two prompts. All 15 comparable final latents matched the prior run byte for byte, as did 14 of 15 decoded RGB images. The remaining image differed by at most one level per 8-bit channel. All 11 configurations returned to the same live CUDA allocation after the second prompt. [Repeated-generation check](FLUX/docs/reproducibility.md#repeated-generation-memory-check) |
| HunyuanVideo 13B | The sampler generated 65 frames at 640 × 480 and 24 fps using CPU offload, 50 steps, first-order prediction, linear fusion and seed 0. Loading all components onto the GPU exceeded the available memory. [Tested configuration](HunyuanVideo/experiments/gpu-smoke/README.md) |

</details>

## Citation

```bibtex
@inproceedings{cheng2026zcache,
  title     = {{Z-Cache}: Accelerating Diffusion Transformers via Self-Reflection},
  author    = {Cheng, Zegang and Wang, Zhikai and Liu, Jiacheng and Tu, Xiaobing
               and Zou, Chang and Chen, Junjie and Ma, Yue and Ma, Zhiyuan
               and Ren, Jinkui and Zou, Likai and Zhang, Linfeng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.01846}
}
```

## Distribution terms

Model weights are obtained separately under their respective upstream terms. The source code has backend-specific licenses.

| Backend | Distribution terms |
| --- | --- |
| [FLUX](FLUX/THIRD_PARTY_NOTICES.md) | The combined program is distributed under GPLv3. Preserve the included MIT and Apache-2.0 notices and make the corresponding source available alongside the wheel. |
| [DiT](DiT/THIRD_PARTY_NOTICES.md) | Meta DiT components may be used and shared for noncommercial purposes under CC BY-NC 4.0 with attribution. The Taylor helpers trace to GPLv3. Permission to redistribute the integrated backend as a whole has not been established. |
| [HunyuanVideo](HunyuanVideo/THIRD_PARTY_NOTICES.md) | Powered by Tencent Hunyuan. The Tencent Hunyuan Community License limits distribution of the native inference code to its defined territory, which excludes the European Union, the United Kingdom and South Korea. The Taylor helpers trace to GPLv3. Permission to distribute the combined backend worldwide has not been established. |
