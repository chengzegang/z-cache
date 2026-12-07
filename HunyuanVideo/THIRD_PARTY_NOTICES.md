# Source attribution and license boundaries

This backend includes recovered, modified original HunyuanVideo source. Its
root `LICENSE.txt` is preserved byte for byte. The full original `Notice` is
followed by the distribution statement specified in section 3(d). The package's
`LicenseRef-HunyuanVideo-Mixed` metadata refers to these materials and the
file-specific terms below; it is not a new license grant.

## Original HunyuanVideo

- Source: [Tencent HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo),
  original 13B generation. The recovered import commit/tree are in
  `SOURCE_MANIFEST.json`. The April 30, 2025 research import matches all 55
  project paths and 54 file blobs of the [April 27 Tencent source](https://github.com/Tencent-Hunyuan/HunyuanVideo/tree/b90511ff6bc27cf9ad8dde92a9cae7e1b14f1fe0).
  The one changed file was the pipeline. The exact checkout used for the
  historical import remains undocumented.
- Official [code agreement](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/LICENSE.txt)
  and [weight agreement](https://huggingface.co/tencent/HunyuanVideo/raw/main/LICENSE)
  are Tencent Hunyuan Community License terms. They cover original code and
  model materials, subject to their stated exceptions and conditions. The
  territory excludes the EU, UK and South Korea. Distribution requirements,
  the 100M MAU clause, and use restrictions remain in the full agreement.
- The original `Notice` preserves Tencent's attribution and third-party
  materials. `LICENSES/Tencent-Distribution-Notice.txt` also retains the notice
  specified by section 3(d). The source manifest compares all 31 packaged
  native modules with the pinned Tencent reference. The imported files that
  differ carry change notices and retain existing attribution.
- No Tencent or other model weights are distributed here. LLaVA/Llama and CLIP
  text encoders have their own source and model terms; their inclusion in a
  user's checkpoint directory does not relicense them.

## File-specific sources

| Included source | Confirmed attribution / evidence |
| --- | --- |
| `src/hyvideo/inference.py` | Recovered native 13B inference code. The new `fusion_weight` argument is explicitly forwarded to the pipeline; its original source terms remain applicable. |
| `src/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py` | Original Hugging Face Apache-2.0 header; states modified from Diffusers 0.29.2. Release changes defer the optional `calflops` import and replace both recovered logarithmic merge sites with the selected fusion policy; native schedule and tail handling are retained. |
| `src/hyvideo/diffusion/schedulers/scheduling_flow_match_discrete.py` | Original Stability AI, Katherine Crowson and Hugging Face Apache-2.0 header; modified from Diffusers 0.29.2. |
| `src/hyvideo/vae/autoencoder_kl_causal_3d.py`, `unet_causal_3d_blocks.py` | Original Hugging Face Apache-2.0 headers; modified from Diffusers 0.29.2. |
| `src/hyvideo/modules/embed_layers.py` | Preserved Ross Wightman copyright and ViT implementation attribution in the source. |
| `src/hyvideo/modules/mlp_layers.py` | Preserved [timm source reference](https://github.com/huggingface/pytorch-image-models/blob/648aaa41233ba83eb38faf5ba9d415d574823241/timm/layers/mlp.py#L13). |
| `src/hyvideo/utils/file_utils.py` | `save_videos_grid` explicitly cites [AnimateDiff util.py](https://github.com/guoyww/AnimateDiff/blob/e92bd5671ba62c0d774a32951453e328018b7c5b/animatediff/utils/util.py#L61). This source snapshot has [Apache-2.0 terms](https://github.com/guoyww/AnimateDiff/blob/e92bd5671ba62c0d774a32951453e328018b7c5b/LICENSE.txt). The recovered version adds float/clamp conversion and changes defaults; it is unchanged by this packaging. |

Apache-2.0 text is included in `LICENSES/Apache-2.0.txt`. Source-level notices
remain in place. A file's attribution does not assign its license to every
other file in its directory.

## Taylor prediction and research wrappers

The two core functions, `derivative_approximation` and `taylor_formula`,
already appear in the April 16, 2025 research DiT tree. Both docstrings
match the [public TaylorSeer-DiT functions](https://github.com/Shenyi-Z/TaylorSeer/blob/19c6783800233df13bf0aa98195fb2ab3df75bf2/TaylorSeer-DiT/taylor_utils/__init__.py), including names of parameters later removed. The public
[HunyuanVideo variant](https://github.com/Shenyi-Z/TaylorSeer/blob/19c6783800233df13bf0aa98195fb2ab3df75bf2/TaylorSeer-HunyuanVideo/hyvideo/modules/taylor_utils/__init__.py)
and FLUX variants use different wording. The public repository added its
[root GPLv3 license on March 13, 2025](https://github.com/Shenyi-Z/TaylorSeer/commit/f38c742e746c44a18dcf60cac37f8418105ae516).
The DiT subtree has no separate license. Its root GPLv3 is the upstream
license evidence for these likely adaptations. The exact external import
and any additional grant have not been established. The upstream GPLv3
text is included in `LICENSES/TaylorSeer-root-GPL-3.0.txt`.

The April 23 research DiT and May 4 research FLUX revisions contain the
same two function syntax trees, including their docstrings. The video
project received a byte-identical copy of the research FLUX file on May 9.
The June 1 video copy at commit `dcf02e368faddb2de6e1adf39f301533ae538240`
matches the eight-function file packaged here (Git blob
`f0eb2fe9abec03dcd139702a0433e17bd6fca2ad`). The other six functions
manage the module cache, compiled prediction, fusion and merged-cache
updates. They are documented in the research history. The intermediate
research FLUX directory supplies no independent Apache grant for the
two earlier DiT functions.

Public worldwide redistribution of the complete package is on hold. The
Tencent agreement limits distribution of Tencent code to its defined
territory. Permission to distribute this combined native implementation
under terms satisfying both the Taylor upstream and the Tencent agreement
has not been established.

## Fusion-policy release changes

The current release replaces the recovered logarithmic fusion with `linear`
(default), `remainder-ratio`, `variance-optimal` and `jet-smoothstep` policies.
The public wrapper passes the selection through native inference to both
feature-merge sites. This changes the imported pipeline's fusion arithmetic;
it is not a byte-identical or numerically unchanged copy of the recovered
implementation. The native sampling schedule and tail handling are retained.
The source manifest records original and packaged hashes and the corresponding
modifications.

New policy logic and interface changes do not relicense the native inference
or pipeline source. The retained Tencent and applicable file-level licenses,
and the Taylor source history described above, apply to their respective portions.
No GPU parity, quality or speed result is established by adding the policies.

## Newly authored wrapper

Only `src/zcache_hunyuanvideo/` and the new `tests/` use
`LICENSES/MIT-wrapper.txt`. This includes the locally implemented, standard-library
policy helper `src/zcache_hunyuanvideo/fusion_weights.py`, which carries an MIT
SPDX identifier. The wrapper, packaging and documentation do not
replace any imported source or model license. Installed dependencies retain
their own distributions' terms.
