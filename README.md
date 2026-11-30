<div align="center">

# B-FOR: Background-Free Objectness Learning for Class-Agnostic Detection

**Dania Batool, Liliana Lo Presti, Marco La Cascia, Filippo Vella**

**BMVC 2026**

[![Paper](https://img.shields.io/badge/arXiv-2608.29232-b31b1b.svg)](https://arxiv.org/abs/2608.29232)
[![BMVC 2026](https://img.shields.io/badge/BMVC-2026-blue.svg)](https://bmvc2026.bmva.org/proceedings/papers/paper_00664/)
[![DOI](https://img.shields.io/badge/DOI-10.5244%2FC.40.172-informational.svg)](https://doi.org/10.5244/C.40.172)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="assets/eccv_problem_diagram.png" width="95%">

</div>

## Overview

Most detectors are trained on the assumption that anything left unlabeled is background. When annotations are incomplete, real but unlabeled objects become negatives, so the detector learns an *objectness bias* toward the annotated categories.

**B-FOR** learns objectness **without background supervision on unlabeled regions**:

- **Dense multi-scale object-center fields.** Detection is treated as predicting an object-center field at each pyramid level. Object hypotheses appear as local maxima, with no anchors and no foreground/background classification.
- **Region-supervised objectness (ROS) loss.** Gaussian soft targets supervise only *inside* annotated boxes. A soft-argmax center-consistency term keeps the peaks centered.
- **Displacement-aware scale fields.** Width and height are predicted at every location as the size of the box that would enclose the object if decoded there. This lets any emergent peak be decoded into a box.

B-FOR improves class-agnostic recall by **more than +10 AR** over prior baselines on unseen-category and cross-dataset benchmarks (PASCAL VOC, MS-COCO, Open Images). It is trained from scratch, with no class labels and no pretrained backbone (~31M parameters).

<div align="center">
<img src="assets/FPN_methodology.png" width="95%">
<p><em>Overview of B-FOR. A ResNet-50 + FPN backbone feeds lightweight per-level heads that predict object-center and scale fields.</em></p>
</div>

## Results

All numbers are class-agnostic average recall at IoU ≥ 0.5.

### Generalization to unseen categories

**VOC 17 → VOC 3** (seen/unseen split, AR@1000)

| Model | Overall | Cow | Boat | TV monitor |
|---|:-:|:-:|:-:|:-:|
| SSD-ag-ad | 72.2 | 83.3 | 68.9 | 66.0 |
| FRCNN-ag-ad | 60.1 | 82.3 | 53.7 | 47.9 |
| B-FOR (w/o FPN) | 37.3 | 46.2 | 29.2 | 37.9 |
| **B-FOR** | **80.3** | 75.3 | 66.6 | **92.2** |

**Cross-dataset unseen categories** (AR@1000)

| Model | VOC20→COCO60 Ovr | Sml | Med | Lrg | COCO80→OI490 Ovr | Sml | Med | Lrg |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CenterNet† | 17.8 | 6.6 | 17.8 | 41.4 | 37.4 | 9.0 | 25.7 | 48.4 |
| FCOS† | – | – | – | – | 41.3 | 7.5 | 24.6 | 55.4 |
| FRCNN-ag-ad | 15.2 | 2.7 | 15.8 | 40.6 | 19.2 | 2.8 | 13.1 | 33.7 |
| SSD-ag-ad | 19.6 | 3.6 | 25.2 | 44.3 | 21.0 | 2.4 | 21.1 | 31.9 |
| UniDetector | 38.1 | **16.4** | 49.6 | 65.2 | – | – | – | – |
| **B-FOR** | **48.7** | 11.0 | **71.1** | **91.8** | **60.2** | 7.2 | **45.6** | **77.5** |

† Evaluated on public class-supervised checkpoints (CenterNet DLA-34, FCOS R-50).

### Cross-dataset class-agnostic generalization (AR@1000)

| Train → Val | AR<sub>Ovr</sub> | AR<sub>Sml</sub> | AR<sub>Med</sub> | AR<sub>Lrg</sub> |
|---|:-:|:-:|:-:|:-:|
| VOC → COCO | 53.9 | 13.8 | 75.8 | 93.5 |
| COCO → VOC | 88.3 | 58.6 | 83.0 | 97.7 |
| COCO → Open Images | 60.9 | 7.7 | 45.7 | 77.3 |

### Reduced objectness bias

On COCO-trained models, the mean objectness score at labeled COCO centers and at unlabeled, LVIS-only object centers differs by Δ = +0.152 for CenterNet and +0.149 for FCOS. For B-FOR the gap shrinks to **Δ = +0.044**, about 3.4× lower.

<div align="center">
<img src="assets/distribution_figure.png" width="90%">
<p><em>Objectness score distributions at labeled (green) and unlabeled (red) object centers.</em></p>
</div>

### Ablation (VOC20 → COCO60, AR@1000)

| Objectness loss | Scale loss | AR<sub>Ovr</sub> | AR<sub>Sml</sub> | AR<sub>Med</sub> | AR<sub>Lrg</sub> |
|---|---|:-:|:-:|:-:|:-:|
| CE (fg/bg) | L1 | 20.8 | 5.2 | 29.6 | 39.7 |
| CE (fg/bg) | Scale field | 27.2 | 5.0 | 40.8 | 52.0 |
| Objectness (ours) | L1 | 18.5 | 0.7 | 22.3 | 50.0 |
| Objectness (ours) | L1 on k×k neighbourhood | 33.4 | 12.9 | 48.1 | 46.8 |
| **Objectness (ours)** | **Scale field (ours)** | **48.7** | 11.0 | **71.1** | **91.9** |

### Qualitative results

<div align="center">
<img src="assets/qualitative.jpg" width="95%">
<p><em>Top-30 detections on COCO val with the COCO80-trained model. Green: ground truth. Red: B-FOR. Many detections are real objects that have no annotation (mirrors, lamps, frames, outlets).</em></p>
</div>

## Repository structure

```
B-FOR/
├── bfor/
│   ├── config.py        # input size (448x448), max boxes per image, pyramid levels
│   ├── data.py          # COCO-format loader, FPN level assignment, level-stratified batches
│   ├── model.py         # ResNet-50 + FPN + per-level object-center / scale-field heads
│   ├── losses.py        # CustomLoss1 (objectness), CustomLoss2 (scale field), CustomLoss2L1 (ablation)
│   ├── metrics.py       # center-localization error used during training
│   ├── train_utils.py   # joint training loop, checkpointing, LR schedule, early stopping
│   └── decode.py        # peak decoding, NMS, COCO export and class-agnostic AR evaluation
├── train.py             # training entry point
├── evaluate.py          # evaluation entry point (AR@1/10/100/1000, IoU 0.5, by object size)
├── demo.py              # single-image inference + visualization
├── tools/make_class_agnostic.py   # category_id = 1 conversion and COCO60 split
└── assets/              # figures used in this README
```

## Installation

```bash
git clone https://github.com/Daniaawan/B-FOR.git
cd B-FOR
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.10–3.13 and TensorFlow 2.16–2.20 (Keras 3).

## Pretrained models

| Training set | Evaluated in the paper on | Download |
|---|---|---|
| PASCAL VOC (20 classes) | VOC20 → COCO60, VOC → COCO | [model_trained_with_voc20.keras](https://github.com/Daniaawan/B-FOR/releases/download/v1.0/model_trained_with_voc20.keras) |
| MS-COCO (80 classes) | COCO80 → OI490, COCO → VOC, COCO → OI | [model_trained_with_coco80.keras](https://github.com/Daniaawan/B-FOR/releases/download/v1.0/model_trained_with_coco80.keras) |

Place them in `weights/`.

## Data

All annotations are in **COCO json format** and are made **class-agnostic**: every box is assigned `category_id = 1` ("object"). This is done for both training supervision and evaluation, so B-FOR never sees class labels, and recall is computed with `useCats = 0`.

```
data/
├── VOC/JPEGImages/                      # VOC 2007+2012 images
├── VOC/voc0712_train_all.json           # VOC20 training
├── VOC/voc0712_train_seen17.json        # VOC 17-class training split
├── VOC/voc0712_val_seen17.json
├── coco/train2017/  coco/val2017/
└── coco/annotations/
    ├── instances_train2017_classagnostic.json
    ├── instances_val2017_classagnostic.json
    └── instances_val2017_no_voc_classagnostic.json   # COCO60
```

**Making a file class-agnostic.** `tools/make_class_agnostic.py` sets every annotation to category 1:

```bash
python tools/make_class_agnostic.py \
  --in  data/coco/annotations/instances_val2017.json \
  --out data/coco/annotations/instances_val2017_classagnostic.json
```

**COCO60 (unseen categories for the VOC20 → COCO60 protocol).** The 20 COCO classes that overlap with PASCAL VOC are removed from COCO val2017, and only the 60 non-overlapping classes are kept in a separate evaluation file. The remaining boxes are then made class-agnostic:

```bash
python tools/make_class_agnostic.py --exclude-voc \
  --in  data/coco/annotations/instances_val2017.json \
  --out data/coco/annotations/instances_val2017_no_voc_classagnostic.json
```

The removed classes are: airplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, dining table, dog, horse, motorcycle, person, potted plant, sheep, couch, train, tv. Because only the 60 unseen classes are in the ground truth, recall measures how well objects of categories never seen in training are found. Detections on VOC-class objects are not penalized, because AR does not count false positives.

The unseen-category splits (VOC 17/3, COCO60, OI490) follow the protocol of Jaiswal et al., *Class-agnostic Object Detection*, WACV 2021.

## Training

```bash
python train.py \
  --train-images data/VOC/JPEGImages --train-json data/VOC/voc0712_train_all.json \
  --val-images   data/VOC/JPEGImages --val-json   data/VOC/voc0712_val_seen17.json \
  --batch-size 4 --out checkpoints/voc20
```

Default settings follow the paper:
- Adam with learning rate 1e-4. The rate is multiplied by 0.3 after 3 epochs without validation improvement, down to 1e-9.
- Early stopping with patience 10.
- Loss weights: λ<sub>obj</sub> = 1 and λ<sub>scale</sub> = 50.
- Scale-field neighbourhood k = 9.
- At most 10 boxes per image and level.
- Joint training of both branches.

Use `--scale-loss l1` to train the L1 ablation, and `--resume` to continue from the latest checkpoint. Training curves are written to `logs/` for TensorBoard. All experiments in the paper were run on a single RTX 4090.

## Evaluation

```bash
python evaluate.py \
  --model weights/model_trained_with_voc20.keras \
  --images data/coco/val2017 \
  --ann data/coco/annotations/instances_val2017_no_voc_classagnostic.json \
  --out predictions/voc20_to_coco60.json
```

This writes the detections and prints COCO AR at IoU 0.5 for maxDets 1/10/100/1000, overall and for small, medium and large objects.

Decoding works per pyramid level:
1. An adaptive 60th-percentile threshold is applied to the object-center field.
2. Local maxima are found with a 9×9 window.
3. The top-K peaks per level are kept.
4. Peaks are converted to boxes using the scale fields.
5. Global NMS is applied at IoU 0.5.

The paper shows that results are stable for percentiles up to about 80 (`--percentile`).

## Demo

```bash
python demo.py --model weights/model_trained_with_coco80.keras --image path/to/image.jpg --out demo_output.jpg --top 30
```

## Citation

```bibtex
@inproceedings{Batool_2026_BMVC,
  author    = {Dania Batool and Liliana Lo Presti and Marco La Cascia and Filippo Vella},
  title     = {Background-Free Objectness Learning for Class-Agnostic Detection},
  booktitle = {37th British Machine Vision Conference 2026, {BMVC} 2026, Lancaster, UK, November 23-26, 2026},
  publisher = {BMVA},
  year      = {2026},
  doi       = {10.5244/C.40.172},
  url       = {https://bmvc2026.bmva.org/proceedings/papers/paper_00664/}
}
```

## Acknowledgements

This work was carried out at the University of Palermo within the PhD programme funded by project PRJ-0055_MARGINE.

## License

Code is released under the [MIT License](LICENSE). The paper figures in `assets/` are from the arXiv version of the paper, which is distributed under CC BY-NC-ND 4.0.
