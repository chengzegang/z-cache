# DiT source attribution and license scope

## Project and third-party components

| Included component | Source and terms |
| --- | --- |
| Release interface, execution accounting and tests | The Z-Cache contributors' [MIT license](LICENSE) covers their contributions. |
| `vendor/models.py` and DiT-derived sampler adaptations, including `vendor/april_schedule.py` | The preserved Meta DiT code is subject to [CC BY-NC 4.0](LICENSES/DiT-CC-BY-NC-4.0.txt). The original “root LICENSE” reference in the header of `models.py` points to Meta's license, bundled here at that path. [Meta DiT](https://github.com/facebookresearch/DiT) |
| `vendor/attention.py` | Retains the Ross Wightman and Zhikai Wang attributions and the original Apache header. [Apache-2.0 text](LICENSES/Apache-2.0.txt) · [timm](https://github.com/huggingface/pytorch-image-models) |
| `vendor/diffusion/` | Contains OpenAI-derived routines with references to the original projects. The historical sampler modifications are recorded in the source manifest. [GLIDE MIT](LICENSES/OpenAI-glide-text2im-MIT.txt) · [guided-diffusion MIT](LICENSES/OpenAI-guided-diffusion-MIT.txt) · [improved-diffusion MIT](LICENSES/OpenAI-improved-diffusion-MIT.txt) |
| `vendor/fusion_weights.py` | The four policy functions derive from the research project's `zcache_fusion/weights.py`. See the source manifest for the imported hash and subsequent changes. |
| `vendor/taylor_utils.py` | Both helpers have a separate upstream history and are discussed below. |

Source paths in the table are relative to `src/zcache_dit/`. The OpenAI
upstreams are [GLIDE](https://github.com/openai/glide-text2im),
[guided-diffusion](https://github.com/openai/guided-diffusion), and
[improved-diffusion](https://github.com/openai/improved-diffusion).

## Taylor helpers used by the model

The first research DiT commit, `e107fef1ed27e590c39129c2f261a15502090656`
(April 16, 2025), already contained `derivative_approximation` and
`taylor_formula`. Both docstrings match the public TaylorSeer-DiT versions,
including their original argument names. The corresponding FLUX and video
versions in the same public repository used different wording. Later research
edits changed the cache interface, initialization and compilation. The complete
file shipped here matches the July 15, 2025 research version in
`047cc755dce7685c4172f492e1687b64d97e0736` (SHA-256
`7dda0c64a9f363cbf50ccb0bd4d6fe5aca9e291ae3b69ed4a09e223830b652f1`).
[Public TaylorSeer-DiT functions](https://github.com/Shenyi-Z/TaylorSeer/blob/19c6783800233df13bf0aa98195fb2ab3df75bf2/TaylorSeer-DiT/taylor_utils/__init__.py)

The public upstream had added its root GPLv3 on March 13, 2025, before
the first research DiT commit. The reviewed DiT subdirectory carried no
separate license. The research history supports the TaylorSeer-DiT attribution
but does not record the exact import or an additional grant for these helpers.
`vendor/models.py` imports and calls both helpers. The provided materials
establish component-level terms; redistribution of the combined implementation
has unresolved GPLv3 and CC BY-NC conditions. The license files are included for
the corresponding sources. [Upstream license commit](https://github.com/Shenyi-Z/TaylorSeer/commit/f38c742e746c44a18dcf60cac37f8418105ae516) · [Bundled upstream GPL text](LICENSES/TaylorSeer-root-GPL-3.0.txt)

The source manifest records research snapshots, SHA-256 values and release
adaptations. The optional April schedule derives from research commit
`f050dde315277823d80acfcb60119c3e5a387f62`. This distribution contains
source code and tests. Checkpoints, VAE weights, datasets and generated samples
are acquired separately under their respective terms.
