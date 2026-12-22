# PCB Defect Detection using ResNet-18 and U-Net

**ECE 4990 Final Project | California State Polytechnic University, Pomona**  
Eric J. Simmons and Mohammad I. Khan

## Project overview

This project investigates automated printed circuit board (PCB) inspection with two deep-learning approaches: a ResNet-18 multi-label classifier for identifying defect categories and a U-Net with a ResNet-18 encoder for spatial localization. The classifier produces six independent confidence scores; the segmentation model predicts six spatial masks that can be converted into approximate defect bounding boxes. Template-based quality inspection reports communicate detected classes, confidence scores and suggested inspection actions.

The primary experiment uses DeepPCB. The results below distinguish the saved experiments from checks performed during the December 21, 2026 reproducibility audit. The original dataset and trained weights were not supplied for the audit; no new full training or inference results are claimed.

## Dataset and preprocessing

DeepPCB contains 1,500 image pairs at 640 x 640 pixels. The notebook's saved output records 1,000 training/validation entries and 500 test entries. The implementation trains on the 1,000 entries and uses the same 500 test entries for validation, model selection and final evaluation. Consequently, the reported results are **development-split results, not independent held-out test estimates**.

The 500-image evaluation split contains 3,140 annotated defect instances (6.28 per image), with 2–13 instances per image. All 500 images contain defects. Counts refer to individual bounding boxes, not the number of positive image-level labels.

| Class ID | Defect | Evaluation instances |
|---:|---|---:|
| 1 | Open | 659 |
| 2 | Short | 478 |
| 3 | Mousebite | 586 |
| 4 | Spur | 483 |
| 5 | Copper | 464 |
| 6 | Pin-hole | 470 |
| | **Total** | **3,140** |

Annotations use `x1 y1 x2 y2 class_id`. Original grayscale images are converted to RGB and resized to 224 x 224 for both models. The classifier uses ImageNet normalization and training augmentations (horizontal/vertical flips, rotation and color jitter). U-Net uses resize and normalization without geometric augmentation in the current segmentation data loader. Its training targets are rectangular masks filled from scaled bounding boxes, not manually traced defect contours.

## Model architecture

```text
DeepPCB test image (640 x 640, grayscale)
                  |
       RGB conversion + resize (224 x 224)
                  |
        +---------+-----------+
        |                     |
  ResNet-18 classifier    U-Net / ResNet-18 encoder
        |                     |
  Six sigmoid scores      Six spatial logit maps
        |                     |
  Threshold decisions     Sigmoid + mask threshold
        |                     |
  Defect categories       Approximate defect regions
        |                     |
  Template-based report   Mask / bounding-box visualization
```

These are two related experiments, not a jointly trained or validated fusion architecture. Template images are used for reference and visualization; the models operate on test images.

### Training configuration

| Setting | Baseline classifier | Regularized classifier | U-Net segmentation |
|---|---|---|---|
| Backbone / encoder | ResNet-18 | ResNet-18 | ResNet-18 |
| Initialization | ImageNet | ImageNet | ImageNet encoder |
| Input | 3 x 224 x 224 | 3 x 224 x 224 | 3 x 224 x 224 |
| Output | 6 probabilities | 6 probabilities | 6 x 224 x 224 logits |
| Parameters | 11,179,590 | 11,179,590 | 14,328,934 |
| Batch size | 16 | 16 | 8 |
| Epochs | 10 | Up to 20 (patience 5) | 20 |
| Optimizer | Adam | Adam | Adam |
| Initial learning rate | 1e-3 | 1e-3 | 1e-4 |
| Weight decay | None | 1e-4 | 1e-4 |
| Dropout | None in head | 0.5 in head | Library default |
| Loss | Binary cross-entropy | Binary cross-entropy | Focal + Dice |
| Scheduler | ReduceLROnPlateau | ReduceLROnPlateau | ReduceLROnPlateau |
| Default threshold | 0.5 | 0.5 | 0.5 |

An extended classification experiment also uses batch size 32, learning rate 2e-3 and up to 20 epochs with early stopping. The saved text comparison reports best validation F1 of 0.9010 but no corresponding final precision, recall or F1.

## Results

### 1. Multi-label classification

Classification precision, recall and F1 are sample-averaged (scikit-learn `average='samples'`), with six independent labels. F1 is the average of per-image F1 values; it need not equal the harmonic mean of the two displayed aggregate metrics.

| Run / evidence | Precision | Recall | F1 |
|---|---:|---:|---:|
| Baseline, saved notebook evaluation at 0.5 | 84.69% | 98.66% | 90.46% |
| Baseline, saved CSV comparison at 0.5 | 85.05% | 98.46% | 90.62% |
| Regularized, saved CSV comparison at 0.5 | 83.42% | 99.81% | 90.22% |
| Baseline, notebook F1 threshold sweep | 85.85% | 98.16% | 90.98% |

The baseline notebook and CSV contain slightly different values; they are retained as separate saved records rather than silently combined. The CSV's baseline best validation F1 is 90.43%, whereas the earlier notebook output reports 90.46%. `model_comparison.txt` also lists a baseline best validation F1 of 90.62%. The underlying checkpoints and full probability arrays are unavailable, so these discrepancies cannot be reconciled. The regularized notebook cells have no stored execution output; the regularized metrics come from the saved comparison artifacts. The threshold sweep was tuned on the evaluation split and is not independent test evidence.

The regularized model trades precision and F1 for higher recall relative to the CSV baseline. Regularization reduced the reported standard deviation of validation loss from 0.03469 to 0.01715 (**50.56% reduction**) and validation F1 standard deviation from 0.00923 to 0.00276 (**70.11% reduction**). Best epoch in that CSV: 9 for baseline, 4 for regularized. These are descriptive results from the saved runs, not proof of improved generalization.

![Classification training comparison](results/complete_training_comparison.png)

#### Audit of saved predictions

The 15 records in `sample_predictions_table.csv` were independently rescored using the notebook's metric function. The recalculated results are:

| Metric | Value |
|---|---:|
| Sample-averaged precision | 83.33% |
| Sample-averaged recall | 100.00% |
| Sample-averaged F1 | 90.42% |
| Exact-match accuracy | 26.67% (4/15) |
| Hamming loss | 16.67% |
| True / false positives / false negatives | 75 / 15 / 0 |
| Images predicted to have all six classes | 15/15 |

This subset is not a new test run and is not representative by assumption. Nevertheless, it demonstrates substantial overprediction: an all-positive classifier produces high recall on defect-rich images without necessarily distinguishing categories. The full evaluation set is also defect-rich, averaging about 4.95 distinct positive labels per image according to the saved notebook output. An always-positive baseline would therefore have about 82.5% sample-averaged precision and 100% recall on that split. Future experiments should compare against that baseline and report exact-match accuracy, per-class specificity and clean-board false-positive rates.

![Regularized classifier confusion matrices](results/confusion_matrices_regularized.png)

### 2. U-Net segmentation and approximate localization

The notebook records training for 20 epochs; the best checkpoint was selected at epoch 19 with validation Dice of 0.7909. The final evaluation at threshold 0.5 uses two distinct aggregation methods:

| Aggregation | Mean precision | Mean recall | Mean Dice / F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Mean of batch/class overlap scores (notebook evaluation) | — | — | 79.09% | 67.73% |
| Per-class pooled pixel counts, macro average (notebook analysis; recalculated in audit) | 80.54% | 76.99% | 78.63% | 65.43% |

These are different averaging methods, not contradictory results. The pooled calculation first sums TP, FP and FN over the evaluation images for each class, then averages the six class metrics. The audit reproduced the pooled results from the notebook's saved pixel counts, not from fresh model inference.

| Defect | Pooled precision | Pooled recall | Pooled Dice | Pooled IoU |
|---|---:|---:|---:|---:|
| Open | 82.99% | 75.02% | 78.80% | 65.02% |
| Short | 63.94% | 66.20% | 65.05% | 48.20% |
| Mousebite | 83.57% | 74.65% | 78.86% | 65.09% |
| Spur | 79.35% | 71.76% | 75.36% | 60.47% |
| Copper | 92.00% | 87.67% | 89.78% | 81.46% |
| Pin-hole | 81.43% | 86.64% | 83.95% | 72.34% |

The stored sweep over thresholds 0.1–0.9 found 0.5 maximized both pooled macro Dice and IoU. Copper had the strongest pooled overlap and short the weakest. The final training epoch had training Dice 0.9653 versus validation Dice 0.7876, indicating a substantial generalization gap on this split. Pixel overlap is measured against box-derived masks; it does not establish exact defect-boundary accuracy or object-detection mAP.

The notebook includes embedded segmentation prediction and predicted bounding-box visualizations. It writes `results/unet_segmentation_predictions.png`, `results/unet_predicted_bounding_boxes.png`, and `results/unet_analysis/` during execution. Standalone copies of those U-Net files were not supplied in the audit; see the saved notebook outputs.

## Quality inspection reporting

The classification notebook experiments with BLIP image captions, confidence scores and domain-specific template reports. The saved BLIP examples describe general PCB appearance rather than reliably identifying individual defect types. Template reports provide more controlled defect descriptions and inspection recommendations, but the materials do not establish a validated 100% report-accuracy rate, quantified economic benefit or production-ready quality assurance. A report should be treated as decision support for a qualified inspector.

![Four-stage inspection visualization](results/detection_pipeline_4stage.png)

## Reproduce the experiments

### Prerequisites

- Python 3.9+ (a compatible Python/PyTorch combination is required)
- PyTorch and torchvision; CUDA/ROCm-compatible GPU recommended for training
- `segmentation-models-pytorch==0.5.0` (recorded notebook version)
- DeepPCB dataset and, for evaluation without retraining, the saved model checkpoints
- Network access or cached ImageNet/BLIP weights if running pretrained-model cells

```bash
git clone https://github.com/esimmons241/ECE_4990_Final.git
cd ECE_4990_Final
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# If using the original dependency file without the U-Net package:
python -m pip install segmentation-models-pytorch==0.5.0
git clone https://github.com/tangsanli5201/DeepPCB.git
mkdir -p models results src
cd notebooks
jupyter notebook 01_EDA_exploration_original.ipynb
```

On Windows, activate the environment using `.venv\Scripts\activate`. Use a suitable PyTorch build for your GPU. Dependency resolution and full installation were not tested in the audit.

Before executing, replace the two machine-specific dataset path assignments in the notebook with:

```python
dataset_path = Path('../DeepPCB').resolve()
pcb_data_path = dataset_path / 'PCBData'
```

The notebook contains exploratory cells, prior parser attempts and repeated experiments. Use a fresh kernel and run the cells in order, checking the final corrected annotation parser. Run model training before checkpoint evaluation unless the corresponding weights are provided. Some later report cells require additional pretrained BLIP weights. The final README-generation cells overwrite the repository README; skip them to preserve this revision.

Expected checkpoints: `models/best_model.pth`, `models/best_model_v2.pth`, `models/best_model_regularized.pth`, `models/best_unet_resnet18_segmentation.pth`. The dataset and model files are excluded by the original `.gitignore` patterns and are not in the supplied snapshot. The original `.gitignore` also contains shell heredoc wrapper lines, which should be removed.

## Reproducibility audit (December 21, 2026)

Executed using Python 3.13.5, PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu. No GPU was available.

| Check | Outcome |
|---|---|
| Notebook execution from first cell | Imports passed; stopped in second cell (zero-based index 1) at missing absolute dataset path |
| Dataset utilities, annotation and path tests | Passed with synthetic fixtures |
| Box-to-mask conversion, Dice and IoU identity tests | Passed with synthetic fixtures |
| Both ResNet-18 classifier forward passes | Passed with random weights, synthetic input and output shape [2, 6] |
| Dataset statistics arithmetic | Passed |
| Saved sample prediction metrics | Recalculated successfully |
| Saved U-Net pooled pixel metrics | Recalculated successfully to four decimals |
| U-Net forward pass | Blocked: segmentation-models-pytorch unavailable |
| Full classifier / U-Net retraining and trained-model evaluation | Blocked: raw dataset and trained checkpoints unavailable; no GPU |

The saved U-Net pixel-count totals differ from the expected per-class total by -2 to +4 pixels, consistent with potential float32 accumulation rounding; integer accumulation should be used in future runs. This does not affect the displayed four-decimal pooled metrics. The audit verifies code components and arithmetic, not the authenticity or repeatability of the original full training runs.

## Limitations and future work

- Create disjoint training, validation and final test splits; select thresholds only on validation data and evaluate once on the untouched test set.
- Include defect-free boards, diverse PCB layouts and manufacturing conditions. The current evaluation set contains only defective images, so board-level pass/fail performance cannot be established.
- Compare with always-positive and conventional image-difference baselines; reduce classification overprediction and report exact-match accuracy, specificity and class-wise precision/recall.
- Preserve full resolution or use patches for small defects; replace box-derived masks with true pixel masks where available. Evaluate object-level localization with appropriate detection metrics.
- Save random seeds, environment versions, checkpoints, raw predictions, training histories and unrounded integer confusion counts. Investigate the U-Net train/evaluation gap and repeat experiments across seeds.
- Validate inspection reports and operational thresholds with domain experts before deployment.

## Project files and references

- `notebooks/01_EDA_exploration_original.ipynb` — EDA, classification, U-Net, reporting, saved outputs
- `src/dataset_utils.py` — annotation parser, class mapping and image path construction
- `results/dataset_stats.json` — evaluation dataset statistics
- `results/model_comparison_final.csv`, `results/model_comparison.txt` — classification comparisons
- `results/sample_predictions_table.csv` — saved example predictions
- [Project repository](https://github.com/esimmons241/ECE_4990_Final)
- [DeepPCB dataset](https://github.com/tangsanli5201/DeepPCB)
- [PyTorch](https://pytorch.org/) and [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- Source project: Fardin Hossain Tanmoy et al., *PCB Defect Detection using Deep Learning* (2025), [pcb-defect-detection](https://github.com/fardinhossain007/pcb-defect-detection).


## Dataset-integrated release (December 2026)

The original archived experiments above remain unchanged. The supplied DeepPCB archive is now available and included. A fresh one-epoch pilot with 802/198/500 train/validation/test images, random initialization, 64-pixel inputs and batch 16 completed for all three architectures. See README.md, runs/real/dataset_audit.json, each model's test_metrics.json and verification/real logs. The pilot is not comparable to historical transfer-learning convergence; regularized sample F1 89.48% is below the always-positive reference 89.76%, and U-Net macro Dice is 1.39%. Full-size training remains to be performed.
