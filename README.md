<!-- Geometric Orbit Representatives for Unaligned 3D Tokenization -->
<!-- Chair of Multimodal Machine Learning, ScaDS.AI Dresden/Leipzig -->
<!-- Contact: Xiang Chen <xiang.chen@uni-leipzig.de> | SPDX-License-Identifier: MIT -->

<div align="center">

# Geometric Orbit Representatives<br>for Unaligned 3D Tokenization

**[BMVC 2026](https://bmvc2026.bmva.org/)** &nbsp;·&nbsp; The 37th British Machine Vision Conference &nbsp;·&nbsp; Lancaster, UK

**Xiang Chen**<sup>1</sup> &nbsp;&nbsp; **Jianhan Mei**<sup>2</sup> &nbsp;&nbsp; **Alexander Binder**<sup>1,3,4</sup>

<sup>1</sup>DSC ScaDS.AI Leipzig, Leipzig University, Germany &nbsp;&nbsp;
<sup>2</sup>Nanyang Technological University, Singapore<br>
<sup>3</sup>ICGI, Oslo, Norway &nbsp;&nbsp;
<sup>4</sup>ICT Cluster, Singapore Institute of Technology, Singapore

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-B5121B?style=for-the-badge&logo=openaccess&logoColor=white)](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00418.pdf)
[![BMVC 2026 Proceedings](https://img.shields.io/badge/BMVC_2026-Proceedings-004A6E?style=for-the-badge&logo=bookstack&logoColor=white)](https://bmvc2026.bmva.org/proceedings/papers/paper_00418/)
[![Supplementary](https://img.shields.io/badge/Supplementary-ZIP-009299?style=for-the-badge&logo=files&logoColor=white)](https://www.bmva-archive.org.uk/bmvc/2026/assets/supplemental/00418.zip)
[![DOI 10.5244/C.40.99](https://img.shields.io/badge/DOI-10.5244%2FC.40.99-5C6773?style=for-the-badge&logo=doi&logoColor=white)](https://doi.org/10.5244/C.40.99)

[![Cite: BibTeX](https://img.shields.io/badge/Cite-BibTeX-D24D45?style=flat-square&logo=googlescholar&logoColor=white)](#citation)
[![CPU Tests](https://github.com/Abrahimovicc/orbit_folding/actions/workflows/ci.yml/badge.svg)](https://github.com/Abrahimovicc/orbit_folding/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)

</div>

<p align="center">
  <a href="https://scads.ai/"><img src="assets/logos/scads-ai.png" height="40" alt="ScaDS.AI Dresden/Leipzig"></a>&nbsp;&nbsp;
  <a href="https://www.uni-leipzig.de/en/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/logos/leipzig-university-dark.png">
      <img src="assets/logos/leipzig-university.png" height="40" alt="Leipzig University">
    </picture>
  </a>&nbsp;&nbsp;
  <a href="https://www.ntu.edu.sg/"><img src="assets/logos/ntu.png" height="40" alt="Nanyang Technological University"></a>&nbsp;&nbsp;
  <a href="https://icgi.no/"><img src="assets/logos/icgi.png" height="40" alt="Institute for Cancer Genetics and Informatics"></a>&nbsp;&nbsp;
  <a href="https://www.singaporetech.edu.sg/"><img src="assets/logos/sit.png" height="40" alt="Singapore Institute of Technology"></a>
</p>

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="Orbit-Folding: rotated observation, geometric representative, LFQ tokenizer, bit-field prior, SDF decoder">
</p>

> **TL;DR** &nbsp; 3D tokenizers usually assume every shape arrives in a shared frame.
> **Orbit-Folding** drops that assumption: a fixed geometric rule folds an arbitrarily
> **SO(3)**-rotated observation onto a reproducible representative, a lookup-free (LFQ)
> tokenizer turns it into a spatial grid of bits, and a masked bit-field prior completes
> hidden bits that a frozen SDF decoder turns back into shape.

## News

- **Nov 2026** &nbsp; The paper is published in the
  [BMVC 2026 proceedings](https://bmvc2026.bmva.org/proceedings/papers/paper_00418/):
  [PDF](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00418.pdf) ·
  [supplementary](https://www.bmva-archive.org.uk/bmvc/2026/assets/supplemental/00418.zip) ·
  DOI [10.5244/C.40.99](https://doi.org/10.5244/C.40.99).
- **Oct 2026** &nbsp; Code released under MIT: geometric representatives, LFQ tokenizer,
  bit-field prior and SDF decoding, with training, benchmark and reproduction tools.

<div align="center">

**[Overview](#overview)** · **[Results](#results)** · **[Installation](#installation)** · **[Quick Start](#quick-start)** · **[Inference](#inference)** · **[Training](#training)** · **[Evaluation](#evaluation)** · **[Reproduce the Paper](#reproduce-the-paper)** · **[Docs](#documentation)** · **[Citation](#citation)**

</div>

## Overview

**A stable frame before a discrete token space.** An unaligned shape is observed
only up to an arbitrary rotation, so tokenization must first choose a stable,
decoder-compatible element of that orbit. Orbit-Folding separates this into three steps:

| 1 &nbsp; Fold out the pose | 2 &nbsp; Tokenize into bits | 3 &nbsp; Complete, then decode |
| :-- | :-- | :-- |
| A fixed geometric rule, PCA plus a deterministic axis lock, selects a representative that is a rotated copy of the input. No pose network; no category labels at inference. | A local tri-plane encoder and lookup-free quantization (LFQ) turn the representative into a spatial grid of bit-structured tokens with broad vocabulary support. | A masked bit-field prior predicts hidden bits. Hard and relaxed LFQ states decode through the same representative-frame SDF decoder, frozen at completion. |

**Geometry fixes the frame; learning makes it reconstructive.** The representative
rule fixes a gauge rather than discovering semantic pose; the tokenizer, prior and
SDF decoder are learned. [Method details](docs/METHOD.md)

<p align="center">
  <img src="assets/orbit_consistency.gif" width="100%" alt="Two rotated observations and their geometric representatives">
</p>
<p align="center"><sub>
  Two independently rotated observations fold to the same frame. Blue/copper halves come
  from their separately computed representatives, with no fitted alignment; jade is a
  third reference. Rendered from <a href="data/attribution.md">licensed sample geometry</a>.
</sub></p>

## Results

### Paper Highlights

| Advantage | Result |
| --- | --- |
| **Cross-dataset stability** | Representative-rule evaluation on **8,192 Objaverse-LVIS assets / 2,882 ScanObjectNN scans**, without retraining. [Datasets and evaluation](docs/BENCHMARKS.md#dataset-stress). |
| **Broad token support** | **96.2%** effective support with LFQ versus **4.5%** with VQ, despite VQ's **96.3%** nominal usage. Matched vocabularies of 8,192 codes; 5,216 ShapeNet test shapes across 55 categories. |
| **Prior-completable bits** | **97.23% bit accuracy** and **78.01% exact-token accuracy** at **50% spatial masking** on the primary completion split. |
| **Reconstruction fidelity** | Quantized CD x 1e3 **0.5343**, EMD x 100 **5.2240**, sign accuracy **80.00%**, and inside-fraction gap **6.76 pp** on 512 test shapes. |
| **Uncertainty-aware decoding** | Relaxed LFQ: **0.98%** decoded failure versus **1.17%** for thresholded bits and **1.56%** for categorical indices at **75% masking** (512 maps). |

Effective support is the entropy-equivalent active fraction of the vocabulary.
Decoded failure uses the unmasked hard-index oracle as its reference.
All values are from the [published paper](https://doi.org/10.5244/C.40.99).

### Token Support

![VQ/LFQ cumulative token mass, nominal usage and effective support](assets/token_support.png)

VQ touches **96.3%** of codes, yet just **33 codes** carry half the token mass;
LFQ needs **3,218**. The figure shows the paper's full-test token frequencies.
Replot the paper result or inspect your own cached LFQ tokens:

```bash
orbit analyze-support --stats data/paper_token_support.json --output outputs/paper_support
orbit analyze-support --tokens outputs/tokens_demo --split test --output outputs/demo_support
```

Both export PNG/PDF plots and JSON metrics, using the paper histograms or the
selected token-cache split, respectively.
[Definitions and custom comparisons](docs/TOKEN_SUPPORT.md)

### Release Results

Selected improvements over the paper on the original 512-object test split.
Completion uses a 12-epoch tokenizer and an 80-epoch bit prior with
[20 additional refinement epochs](docs/TRAINING.md#sparse-context-refinement):

| Masking | Metric | Paper | Release (+20 Epochs) |
| --- | --- | ---: | ---: |
| 50% | Bit accuracy | 97.23% | **97.97%** |
| 50% | Exact-token accuracy | 78.01% | **82.40%** |
| 75% | Bit accuracy | 96.33% | **97.36%** |
| 75% | Exact-token accuracy | 73.85% | **79.09%** |
| 90% | Bit accuracy | 89.58% | **95.98%** |
| 90% | Exact-token accuracy | 37.88% | **72.86%** |

With the same 12-epoch tokenizer and
[distance calibration](docs/TRAINING.md#distance-calibration), all **512/512**
test meshes remain valid. Reconstruction improvements:

| Metric | Paper | Release (Distance Calibration) |
| --- | ---: | ---: |
| Raw reconstruction CD x 1e3 | 0.5347 | **0.5230** |
| Raw SDF sign accuracy | 79.30% | **81.87%** |
| Quantized SDF sign accuracy | 80.00% | **80.48%** |

## Installation

Python 3.10+ and PyTorch 2.4+ are required. Install
[PyTorch for your CPU or CUDA version](https://pytorch.org/get-started/locally/), then:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU example; replace with the appropriate CUDA wheel for GPU training.
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

No custom CUDA extensions or display server are required. The paper-style
Open3D renderer needs EGL; a software renderer is also provided.
On minimal Debian/Ubuntu systems, install the Open3D runtime libraries first:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libegl1 libgl1
```

## Quick Start

**Fold a rotated shape, no trained weights needed.** The representative rule is
purely geometric, so it works right after installation. Run from this directory:

```python
import numpy as np, open3d as o3d, torch
from orbit_folding import random_rotations, representative_frame

mesh = o3d.io.read_triangle_mesh("data/samples/raw/fox.ply")
points = torch.from_numpy(np.asarray(mesh.sample_points_uniformly(8192).points))
points = points - points.mean(dim=0)          # object-centred (N, 3) observation

rotated = points @ random_rotations(1, device="cpu", dtype=points.dtype)[0].T
a = points @ representative_frame(points)     # fold the original
b = rotated @ representative_frame(rotated)   # fold an arbitrarily rotated copy
print(f"max difference: {(a - b).abs().max():.1e}")  # numerical precision, ~1e-13
```

Near-symmetric shapes can switch frames; see the
[frame contract](docs/METHOD.md#observations-and-frames).

**Train on the bundled samples.** Four [licensed real models](data/attribution.md)
are included:

```bash
orbit verify-data
orbit preprocess --input-dir data/samples/raw --output data/samples/processed \
  --surface-points 4096 --query-points 8192 --uniform-points 2048

orbit train-tokenizer --config configs/tokenizer_demo.yaml \
  --data data/samples/processed --output outputs/tokenizer_demo \
  --device cpu --threads 2 --epochs 2 --max-steps 2

orbit cache-tokens --checkpoint outputs/tokenizer_demo/last.pt \
  --data data/samples/processed --output outputs/tokens_demo

orbit train-prior --config configs/prior_demo.yaml \
  --data outputs/tokens_demo --output outputs/prior_demo \
  --device cpu --threads 2 --epochs 2 --max-steps 2
```

The **2 train / 1 validation / 1 test** split is preserved throughout
preprocessing, tokenizer training and completion. Pretrained weights are not
yet published; see [checkpoint pairing and status](docs/PRETRAINED.md).

## Inference

With a locally available [verified pretrained pair](docs/PRETRAINED.md), encode a mesh or point
cloud and decode it without preparing SDF labels:

```bash
orbit verify-weights --directory checkpoints/official
orbit encode --checkpoint checkpoints/official/reconstructive/tokenizer.pt \
  --input data/samples/raw/teacup.ply --output outputs/cup.npz \
  --normalization legacy-bbox
orbit decode --checkpoint checkpoints/official/reconstructive/tokenizer.pt \
  --tokens outputs/cup.npz --output outputs/cup_mesh.ply
```

Add `--prior checkpoints/official/reconstructive/prior.pt --mask-ratio 0.5`
to decode a completed token field. Outputs retain coordinate recovery and
tokenizer identity; existing files are never silently overwritten.
See [input normalization](docs/INFERENCE.md#input-protocol) for centroid and
model-space input options.
[Input formats and Python integration](docs/INFERENCE.md#python-integration)

## Training

Use your validated data with the reference architecture presets:
include a disjoint `val` split, or explicitly disable validation in the config.

```bash
orbit train-tokenizer --config configs/tokenizer_paper.yaml \
  --data data/imported --output outputs/tokenizer --device cuda --workers 4

orbit cache-tokens --checkpoint outputs/tokenizer/last.pt \
  --data data/imported --output data/tokens --device cuda

orbit train-prior --config configs/prior_paper.yaml \
  --data data/tokens --output outputs/prior --device cuda --workers 4
```

For multiple GPUs, launch either training command through `torchrun`:

```bash
torchrun --standalone --nproc-per-node=4 -m orbit_folding train-tokenizer \
  --config configs/tokenizer_paper.yaml --data data/imported \
  --output outputs/tokenizer_ddp --device cuda --workers 4
```

Training prints reconstruction or hidden-bit metrics, records every term in
`metrics.jsonl`, and saves `last.pt` and `training.png`. Fixed held-out validation
is recorded separately in `validation.jsonl`; `best.pt` tracks its best score.
Use a fresh output directory for a new run, or explicit `--resume`.
For fine-tuning, use [`--init-checkpoint`](docs/TRAINING.md#initialize-from-weights);
it loads weights without restoring the old optimizer or training schedule.
To inspect a checkpoint:

```bash
orbit plot-training --run outputs/tokenizer_demo --data data/samples/processed
orbit plot-training --run outputs/prior_demo --data outputs/tokens_demo
```

<details>
<summary>View actual sample-run curves</summary>

These unsmoothed curves come from a 64-update CPU run on the bundled samples,
with held-out validation and a best-score marker.
Checkpoint field slices and bit maps are in
[the training guide](docs/TRAINING.md#example-outputs).

![Tokenizer training curves](assets/training/tokenizer_curves.png)
![Bit-prior training curves](assets/training/prior_curves.png)

</details>

[Data preparation and units](docs/DATA.md) ·
[Batch size, resume and diagnostics](docs/TRAINING.md) ·
[Checkpoint conversion](docs/CHECKPOINTS.md)

## Evaluation

```bash
orbit evaluate stability --data data/samples/processed --split test \
  --jitter 0.0025 --output outputs/stability

orbit evaluate reconstruction --data data/samples/processed \
  --checkpoint outputs/tokenizer_demo/last.pt --resolution 64 \
  --save-meshes --output outputs/reconstruction

orbit evaluate completion --data data/samples/processed \
  --tokens outputs/tokens_demo --tokenizer outputs/tokenizer_demo/last.pt \
  --prior outputs/prior_demo/last.pt --mask-ratio 0.75 --resolution 64 \
  --save-meshes --output outputs/completion
```

| Command | Measures |
| --- | --- |
| `stability` | Matched PCA-only and locked frames on the same reference. |
| `reconstruction` | SDF error, token support and decoded mesh validity. |
| `completion` | Hidden-bit/token correctness and oracle/hard/relaxed field decoding. |

[Metric definitions and outputs](applications/README.md#field-evaluation).
For fixed-mask token metrics, use `orbit evaluate tokens`;
see the [benchmark recipes](docs/BENCHMARKS.md#train-to-metrics).

### Rotating Point Clouds

Reproduce the README animation (seeded; increase `--width`, `--height`
and `--frames` for a higher-resolution version):

```bash
EGL_PLATFORM=surfaceless orbit visualize --data data --sample-id fox \
  --output outputs/fox.gif --renderer open3d --points 8192 \
  --width 1280 --height 427 --supersample 3 --frames 72 --fps 12
```

Use `--renderer software` when EGL is unavailable.

### Tests

Independent scripts are in [tools/](tools/); tests are in [tests/](tests/):

```bash
pytest -q -m "not distributed"
pytest -q -m distributed  # two CPU processes
ruff check src tools applications tests  # lint, as in CI
```

## Reproduce the Paper

| Experiment | Model / Cohort | Entry Point |
| --- | --- | --- |
| Primary token completion | `tokenizer_matched.yaml`, K=4096, matched 4096-train / 512-test IDs | [`tools/reproduce.py`](docs/BENCHMARKS.md#train-to-metrics) trains, caches, fits both priors and measures tokens/meshes. [Release results](#release-results). |
| Decoded reconstruction fidelity | `tokenizer_matched.yaml`, K=4096, matched 512-object test split | [`orbit benchmark fidelity`](docs/BENCHMARKS.md#decoded-fidelity) for mesh CD/EMD and signed-field fidelity. |
| Full-shape decoded boundary | `tokenizer_paper.yaml`, K=4096, full ShapeNet cohort | [`orbit benchmark decode` / `geometry`](docs/BENCHMARKS.md#decoded-boundary-metrics), using the full-shape tokenizer/prior pair. |
| VQ/LFQ support | Matched K=8192 caches, identical input IDs and grids | [`orbit benchmark support`](docs/BENCHMARKS.md#fresh-token-support). [Paper visualization](#token-support). |
| Rotation/noise stability | ShapeNet / Objaverse / ScanObjectNN point observations | [`orbit benchmark stability`](docs/BENCHMARKS.md#dataset-stress), with dataset adapters and matched rotation/noise evaluation. |

Use `tokenizer_matched.yaml` for primary completion and decoded fidelity, and
`tokenizer_paper.yaml` for the full-shape decoder. The [benchmark guide](docs/BENCHMARKS.md) provides
the training and evaluation commands; the [data guide](docs/DATA.md) covers
dataset access, preprocessing and the four bundled examples.

[VQ and categorical baselines](docs/BASELINES.md) use the same engine:
`tokenizer_vq_matched.yaml` selects learned-centroid VQ, and
`prior_categorical_paper.yaml` trains a masked-index prior on LFQ or VQ caches.
Small CPU presets and complete comparison commands are included.
What has and has not been reproduced is recorded in the
[reproduction report](docs/REPRODUCTION.md).

## Applications

| Example | Entry Point | Purpose |
| --- | --- | --- |
| [Orientation inspection](applications/README.md#orientation-inspection) | [inspection.py](applications/inspection.py) | Check frame repeatability under rotation and point noise. |
| [Asset token caching](applications/README.md#asset-token-caching) | [catalog.py](applications/catalog.py) | Export reusable LFQ fields with sample splits and tokenizer provenance. |
| [Mesh / point-cloud integration](docs/INFERENCE.md#python-integration) | [inference.py](src/orbit_folding/inference.py) | Encode observations and export reconstructed or completed meshes from Python. |
| [Reconstruction and completion](applications/README.md#field-evaluation) | [evaluate.py](tools/evaluate.py) | Inspect implicit fields and export decoded meshes. |

## Documentation

| Guide | Contents |
| --- | --- |
| [Method](docs/METHOD.md) | Representative rule and exact axis lock, units, architecture, losses, LFQ state interface |
| [Data](docs/DATA.md) | Mesh and array import, units, existing SDF data, token-cache types |
| [Training](docs/TRAINING.md) | Configuration, fine-tuning, resume, held-out validation, calibration, sparse-context refinement |
| [Inference](docs/INFERENCE.md) | Python integration, input protocols, paper mesh export, masked completion |
| [Benchmarks](docs/BENCHMARKS.md) | Paper-metric protocols: fidelity, decoded boundary, token support, dataset stress |
| [Baselines](docs/BASELINES.md) | Learned-centroid VQ and categorical-prior controls |
| [Token support](docs/TOKEN_SUPPORT.md) | Nominal usage versus effective support; your own caches |
| [Reproduction](docs/REPRODUCTION.md) · [Validation](docs/VALIDATION.md) | Verified results, from-scratch runs, audits and remaining limits |
| [Checkpoints](docs/CHECKPOINTS.md) · [Pretrained](docs/PRETRAINED.md) | Portable format, compatibility and pretrained-pair status |

## Citation

If this work is useful for your research, please cite the paper and consider
starring the repository. GitHub's **Cite this repository** button provides the
same reference from [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{chen2026geometric,
  title     = {Geometric Orbit Representatives for Unaligned 3D Tokenization},
  author    = {Chen, Xiang and Mei, Jianhan and Binder, Alexander},
  booktitle = {Proceedings of the British Machine Vision Conference (BMVC)},
  publisher = {British Machine Vision Association},
  year      = {2026},
  doi       = {10.5244/C.40.99},
  url       = {https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00418.pdf}
}
```

## License

Original code: [MIT](LICENSE). Sample data and affiliation logos retain their
owners' rights; see [third-party notices](THIRD_PARTY_NOTICES.md).

**Acknowledgements.** LFQ and VQ are provided by
[vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch).
The four example models are derived from the
[Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets).

**Contact.** Please open a [GitHub issue](https://github.com/Abrahimovicc/orbit_folding/issues).
