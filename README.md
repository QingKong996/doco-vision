# DOCO — Detect Objects with Code Only

A pure classical computer-vision and non-neural statistical object detector for PASCAL VOC (20 classes), built strictly **without** neural networks, pretrained features, neural teachers, or gradient descent.

## Final Official PASCAL VOC 2007 Test Result

Evaluated once on all **4,952** official `VOC2007 test` images (`VOCtest_06-Nov-2007.tar`, MD5 `b6e924de25625d8de591ea690078ad9f`) from raw pixels using the official VOC07 11-point AP@50 protocol (ignoring `difficult`, duplicates counted as false positives, negative images preserved):

- **Official VOC2007 test mAP@50 (Top-20)**: **`55.56%`** (`55.5582%`; Top-40: `55.55%`)
- **Operating points on VOC2007 test**:
  - `score >= 0.2`: `TP = 6,693`, `FP = 4,218`, Precision `61.34%`, Recall `55.63%`
  - `score >= 0.3`: `TP = 6,159`, `FP = 2,603`, Precision `70.29%`, Recall `51.19%`
  - `score >= 0.4`: `TP = 5,638`, `FP = 1,725`, Precision `76.57%`, Recall `46.86%`
  - `score >= 0.5`: `TP = 5,032`, `FP = 1,132`, Precision `81.64%`, Recall `41.82%`

### Historical VOC2007 Test Comparison (4,952 Images, 11-pt AP@50)

| Detector | Paradigm | VOC2007 test mAP@50 |
| --- | --- | :---: |
| DPM v5 (Felzenszwalb et al.) | Classical HOG + Latent SVM | 33.7% |
| SegDPM + Context (Fidler et al., CVPR 2013) | Classical parts + segmentation | 40.7% |
| Regionlets (Wang et al., ICCV 2013) | Classical non-CNN SOTA | 41.7% |
| Fast YOLOv1 (Redmon et al., CVPR 2016) | ImageNet-pretrained CNN | 52.7% |
| R-CNN AlexNet (Girshick et al., CVPR 2014, no bbox reg) | ImageNet-pretrained CNN | 54.2% |
| **DOCO (final multi-stage pipeline)** | **Pure classical CV + closed-form statistics (zero NN, zero GD)** | **55.56%** |
| YOLOv1 (Redmon et al., CVPR 2016) | ImageNet-pretrained CNN | 63.4% |

### Per-Class VOC2007 Test AP@50 (Top-20, mAP = 55.56%)

| Class | AP@50 | Class | AP@50 | Class | AP@50 | Class | AP@50 |
| --- | :---: | --- | :---: | --- | :---: | --- | :---: |
| `aeroplane` | 68.38% | `bus` | 67.49% | `diningtable` | 59.89% | `pottedplant` | 32.29% |
| `bicycle` | 67.96% | `car` | 73.74% | `dog` | 51.49% | `sheep` | 56.51% |
| `bird` | 35.67% | `cat` | 57.84% | `horse` | 69.53% | `sofa` | 57.72% |
| `boat` | 39.11% | `chair` | 30.53% | `motorbike` | 65.76% | `train` | 63.30% |
| `bottle` | 35.58% | `cow` | 61.46% | `person` | 55.75% | `tvmonitor` | 61.19% |

## Development Progression (`VOC2007 val`, 2,510 Images)

All development decisions used `VOC2007 train` (2,501) + `VOC2012 trainval` (11,540) for fitting and `VOC2007 val` (2,510) for validation without touching `VOC2007 test`.

| Milestone | Scope | VOC2007 val mAP@50 | `@0.3` TP / FP |
| --- | --- | :---: | :---: |
| `0.10` (`v10-full-cold`) | Standalone production CLI (1-view fast) | 41.69% | 2,043 / 972 |
| `0.9` (`separate-parts`) | Standalone production CLI (1-view strong) | 43.99% | 2,290 / 1,203 |
| `0.11` (`views-full`) | Standalone production CLI (11-view fast) | 44.89% | 2,401 / 1,043 |
| Multi-kernel relational fusion (`exp1b`) | Cached 32-box Nystrom Kernel Ridge | 50.37% | 2,819 / 1,232 |
| Unified 6-encoder cascade (`exp7d`) | 11-view + strong pool (40 boxes) + `crops_v2` + `landmarks_v2` + `shape_v2` | 52.59% | 3,004 / 1,428 |
| Cascade re-verification + context graph (`exp8`) | Re-verified `crops_v2` + pairwise object-object spatial graph | 52.80% | 3,049 / 1,444 |
| Final `trainval07` multi-stage pipeline (`final_step2`) | Raw-image end-to-end on `VOC2007 test` (adds `regionlets_v1` at Stage-3) | **55.56% (test)** | **6,159 / 2,603 (test)** |

## Algorithmic Constraints & Methods

- **Strictly forbidden in fitting and inference**: neural networks, pretrained backbones/features, neural teachers/distillation, and gradient descent (no SGD, L-BFGS, GBDT, MLP, or deep frameworks).
- **Allowed and used**:
  - **Classical descriptors**: multi-scale RootSIFT, Opponent Lab chromatic gradients, uniform & dual-sign LBP, YCrCb/Lab/HSV color histograms, Canny contour & color-region proposals, integral feature maps, 6-band spatial + exterior context ring Fisher vectors (`crops_v2`), 7-cell spatial pyramid max-pooling + 10-region Log-Euclidean region covariance (`regionlets_v1`), 24x24 mirrored landmark Fisher grids (`landmarks_v2`), and reflection-symmetric degree-4 boundary kernels (`shape_v2`).
  - **Non-neural statistical solvers**: PCA, diagonal GMM EM, K-Means viewpoint/pose sub-class clustering (120 sub-classes), closed-form Cholesky linear & multi-kernel Nystrom Ridge (`scipy.linalg.blas.ssyrk` + `scipy.linalg.lapack.sposv`), and greedy variance-split `ExtraTreesRegressor`.

## Repository Layout

- **Core standalone detector (`0.11.0`, root `*.py`)**: End-to-end CLI for training (`doco.py`), evaluation (`evaluate.py`), and raw-image / OpenCV BGR inference (`predict.py`), covered by the `test_*.py` unit test suite.
- **Final 55.56% multi-stage pipeline (`experiments/`)**:
  - `exp3_shape_v2.py` — 2-stage coarse + fine degree-4 symmetric kernel box refiner and IoU predictor.
  - `exp4_crops_v2.py` — 6-band opponent-color + dual-LBP + exterior context ring Fisher verifier (Dual Heads A & B).
  - `exp6_landmarks_v2.py` — 24x24, 192-word mirrored landmark Fisher grid.
  - `exp10_regionlets_cov_maxpool.py` — spatial pyramid max-pooling + 10-region Log-Euclidean covariance + 120 viewpoint sub-classes.
  - `exp7a_unified_pool.py`, `exp7b_extract_grand.py`, `exp7c_grand_fusion.py`, `exp8_refined_crops_graph.py` — unified proposal pool, 6-encoder extraction, Stage-0/1/2 multi-kernel Nystrom Ridge, and pairwise spatial context graph.
  - `final_step1_export_and_fit.py`, `final_step2_infer_test07.py` — exact primal compound-scene export, `VOC2007 trainval` Stage-0/1/2/3 fitting, and end-to-end raw-image `VOC2007 test` inference and evaluation.
  - `exp9_zoom_superpixel.py` — 3x3 high-res zoom + Lab/HSV color-region proposal study (raises VOC07 val raw recall from 87.38% to 92.18%).

## Quick Start (Standalone `0.11.0` CLI)

```bash
uv sync
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python doco.py runs/views-full --views 11 --full-dev --workers 24 --resume
.venv/bin/python evaluate.py runs/views-full
.venv/bin/python predict.py runs/views-full path/to/image.jpg --min-score 0.3
```

## License

MIT — see [LICENSE](LICENSE).
