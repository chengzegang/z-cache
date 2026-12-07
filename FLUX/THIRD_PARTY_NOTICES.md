# Third-party notices and source attribution

Z-Cache for FLUX 0.3.4, dated 2026-12-07, is distributed as a combined work
under the [GNU General Public License, version 3](LICENSE). Z-Cache contributors
adapted the upstream kernels and pipelines as recorded below. The TaylorSeer-DiT
material follows TaylorSeer's project GPLv3 terms. The existing [MIT
grant](LICENSES/MIT-project.txt) covers project-owned contributions and the
[Apache-2.0 terms](LICENSES/Apache-2.0.txt) cover their attributed components.
Both notices accompany the combined distribution. The SPDX conjunction in
package metadata records these licenses. The combined program uses GPLv3.
It carries the warranty disclaimers in the accompanying licenses.

The corresponding source distribution is `zcache_flux-0.3.4.tar.gz`. It
contains the preferred form of this package for modification, including its
Python modules, tests, build metadata and dependency lock. When serving the
wheel, offer the matching source archive at the same location with equivalent
access and no additional charge.

## Adapted FLUX and TaylorSeer code

The extracted core is identified by `SOURCE_MANIFEST.json`.

| Included file | Source and adaptation |
| --- | --- |
| `src/zcache_flux/hooks.py` | FLUX block forwards adapted to the installed Diffusers hook API. The Taylor prediction and fusion kernels preserve the operation order and compilation boundaries of the earlier research integration. |
| `src/zcache_flux/taylor.py` | Finite differences and prediction from the earlier research integration, adapted to typed per-site histories, transactional updates and tensor trees. The module also implements Z-Cache past/future fusion. |
| `src/zcache_flux/diffusers_runtime.py` | Integration with installed `FluxPipeline` preparation, scheduler and decoding helpers; it does not bundle the Diffusers pipeline or model implementation. |

### Taylor prediction history

An April 2025 research DiT implementation retained the two function docstrings
of the public [TaylorSeer-DiT helpers](https://github.com/Shenyi-Z/TaylorSeer/blob/19c6783800233df13bf0aa98195fb2ab3df75bf2/TaylorSeer-DiT/taylor_utils/__init__.py).
The May research FLUX integration retained the DiT wording and cache-update
structure, introduced FLUX stream indexing and included an initialization
excerpt matching the public TaylorSeer-FLUX helper. The later research FLUX
kernel used a zero tensor and accumulated the Taylor terms in place. The
current hook keeps that calculation order. Its factor histories and hook
interfaces were rewritten for this package.

TaylorSeer published its Taylor implementations on 2025-03-10. On
2025-03-13, the repository maintainer added its
[root GPLv3 license](https://github.com/Shenyi-Z/TaylorSeer/commit/f38c742e746c44a18dcf60cac37f8418105ae516).
The DiT Taylor helper has no more specific license in that revision. The
research implementation incorporating that material dates to April 2025.
The FLUX subtree includes its own Apache-2.0 license. This release uses
GPLv3 for the combined program and retains the applicable terms for the
permissively licensed parts. [Apache Software Foundation's GPL compatibility
statement](https://www.apache.org/licenses/GPL-compatibility.html).

### Upstream references

- [TaylorSeer](https://github.com/Shenyi-Z/TaylorSeer), commit
  `704ee98c74f7f04da443daa3c0aa2cc7803d86e3`, specifically
  [`TaylorSeer-FLUX/src/flux/taylor_utils/__init__.py`](https://github.com/Shenyi-Z/TaylorSeer/blob/704ee98c74f7f04da443daa3c0aa2cc7803d86e3/TaylorSeer-FLUX/src/flux/taylor_utils/__init__.py)
  and the FLUX block implementation. Attribution: TaylorSeer contributors.
  The relevant FLUX subproject has its own
  [`TaylorSeer-FLUX/LICENSE`](https://github.com/Shenyi-Z/TaylorSeer/blob/704ee98c74f7f04da443daa3c0aa2cc7803d86e3/TaylorSeer-FLUX/LICENSE),
  containing Apache-2.0.
- [Black Forest Labs FLUX inference code](https://github.com/black-forest-labs/flux),
  including the [FLUX block layout](https://github.com/black-forest-labs/flux/blob/c00d7c60b085fce8058b9df845e036090873f2ce/src/flux/modules/layers.py)
  used by the earlier integration. Attribution: Black Forest Labs.
- [Hugging Face Diffusers v0.39.0](https://github.com/huggingface/diffusers/tree/v0.39.0)
  supplies the installed model, pipeline, scheduler and hooks under
  [Apache-2.0](https://github.com/huggingface/diffusers/blob/v0.39.0/LICENSE).
  The preparation and decoding steps follow the
  [FluxPipeline workflow](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/flux/pipeline_flux.py).
  Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.

The earlier FLUX transformer adaptation carried this notice, retained here for
the cached-forward source lineage:

```text
Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX Team.
All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

The earlier tensor helpers were refactored into typed history, public hook
adapters and explicit replay state. The source manifest preserves the imported
baseline hashes; the public CLI, packaging and documentation are later
project-owned additions. No claim is made that upstream code has been
relicensed under MIT.

## Installed dependencies

PyTorch, Diffusers, Transformers, Accelerate, NumPy, Pillow, Hugging Face Hub
and their dependencies are installed separately. Their distributions contain
their own license and attribution materials. This repository does not vendor
those distributions. FLUX dependency versions and its PyTorch wheel source are
specified in this project's `pyproject.toml` and lock file.

## Model weights

FLUX.1-dev weights are obtained separately from Black Forest Labs. The default
snapshot is revision `3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`; its
[model license](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/3de623fc3c33e44ffbe2bad470d0f45bccf2eb21/LICENSE.md)
is the FLUX.1 [dev] Non-Commercial License v1.1.1. The software licenses cover the distributed code.
The model license governs use and redistribution of the weights. Obtain model access and
follow the terms of the selected model snapshot. No weights are included in
the source, wheel or sdist.
