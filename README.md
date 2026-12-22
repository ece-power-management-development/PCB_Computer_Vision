# PCB Defect Detection | ECE 4990

**Eric J. Simmons and Mohammad I. Khan** — California State Polytechnic University, Pomona

A runnable refactor of the original PCB defect detection project. The program classifies six defect categories using ResNet-18, segments approximate defect regions using a ResNet-18 encoder U-Net, and generates inspection reports. The original notebook and historical results are preserved separately.

## Quick start (dataset downloaded separately)

Use Python 3.10–3.13 with a compatible PyTorch/torchvision pair. Extract the ZIP and open a terminal in the `PCB_Defect_Detection` directory.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python pcb.py check-data --data /path/to/DeepPCB
python -m unittest discover -s tests -v
python -m unittest discover -s tests -v
```

The optional `python pcb.py demo` creates 16 artificial PCB images and matching DeepPCB-style annotations, trains the regularized classifier and U-Net for one epoch each, reloads the best checkpoints, evaluates four held-out synthetic images, and generates JSON/text reports and a segmentation overlay. It runs on CPU by default and does not download pretrained weights. Its low/variable scores are **not real PCB accuracy**. The outputs are written to `runs/demo/`. Generated run outputs and model checkpoints are not tracked in this repository.

## Run on DeepPCB

The DeepPCB dataset is intentionally not stored in this repository because its image archive is too large. Obtain it from the original dataset developer's repository: [tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB), and extract it locally as `DeepPCB/` (or pass its path with `--data`). The default seed-42 split contains 802 training, 198 validation and 500 official test images; the test contains 3,140 boxes and no annotation-empty images. DeepPCB includes artificially added defects as described by its authors, so it is a benchmark rather than a production-line validation set.

Run the complete short real-data pipeline (three models, one epoch, 64 × 64 inputs by default):

```bash
python pcb.py real-demo
```

For the full-sized experiment, use the following individual commands. Set a longer epoch budget and choose hyperparameters on validation, not on the official test set.
```bash
python pcb.py check-data --data DeepPCB
python pcb.py train --data DeepPCB --model baseline --epochs 10 --batch 16 --out runs/baseline --pretrained
python pcb.py train --data DeepPCB --model regularized --epochs 20 --batch 16 --out runs/regularized --pretrained
python pcb.py train --data DeepPCB --model unet --epochs 20 --batch 8 --out runs/unet --pretrained
```

The `--pretrained` flag downloads ImageNet ResNet-18 weights if not already cached. Omit it for offline random initialization (different training behavior). The program automatically selects CUDA, Apple MPS, or CPU; pass `--device cpu` to override. Use a compatible GPU-specific PyTorch installation if applicable. For limited memory use `--batch 2`; image size defaults to 224 and must be at least 64 and divisible by 32. Training uses group-disjoint validation selected from `trainval.txt` with a seed of 42 by default. The official `test.txt` remains excluded from training and model selection. The official split can share PCB template groups with the training split (as seen in the archived notebook); independent images do not imply independent board layouts. The validation fraction applies to groups, not exact image counts. Training requires at least two groups.

Each run saves `best.pt`, `config.json`, `splits.json`, and `history.json`. Checkpoints contain architecture metadata and weights. Choose distinct output directories for different experiments. By default, the baseline has no head dropout or weight decay, the regularized classifier uses dropout 0.5 and weight decay 1e-4, and U-Net uses focal + Dice loss with a learning rate of 1e-4. Classification uses stable BCE-with-logits; all probabilities are obtained via sigmoid. Augmentation uses matched random horizontal/vertical flips on images and masks. The default threshold is 0.5; choose thresholds using validation only, before final test evaluation.

### Evaluate

```bash
python pcb.py evaluate --data DeepPCB --checkpoint runs/regularized/best.pt --out runs/regularized/test_metrics.json
python pcb.py evaluate --data DeepPCB --checkpoint runs/unet/best.pt --out runs/unet/test_metrics.json
```

Metrics include per-class integer TP/FP/FN/TN, macro precision/recall/F1, and, for classification, sample averages, exact match, Hamming loss and an always-positive baseline. Segmentation reports pooled per-class pixel Dice/IoU and their macro averages. Undefined ratios are set to zero. The test metric JSON identifies the split, threshold, selected epoch and whether synthetic data was involved. Avoid tuning hyperparameters against test scores.

### Predict and generate quality reports

```bash
python pcb.py predict --image DeepPCB/PCBData/group20085/20085/20085000_test.jpg --checkpoint runs/regularized/best.pt --out runs/inspection_classifier
python pcb.py predict --image DeepPCB/PCBData/group20085/20085/20085000_test.jpg --checkpoint runs/unet/best.pt --out runs/inspection_unet
```

Substitute any actual image path. Classifier reports six scores and detected categories; U-Net reports connected mask regions, approximate boxes in original image coordinates, mean region scores, raw probability maps (`probabilities.npz`), and `overlay.png`. `--min-area 4` is the default minimum region area in model-input pixels. Reports are advisory and do not certify defect-free boards. No external captioning service is needed.

## Results: saved original experiments vs verified software tests

Historical results from `results/model_comparison_final.csv` and the original notebook are retained, not reproduced by the refactor.

See [EXPERIMENTS.md](EXPERIMENTS.md) for the original experiment audit, averaging methods, saved results and limitations. The new implementation changes the data split, loss numerics, augmentation and U-Net decoder; do not expect identical metrics. Its native PyTorch U-Net has 14,328,166 parameters versus the historical segmentation-models-pytorch implementation's 14,328,934. The old U-Net checkpoints are not compatible with the new decoder, and the new checkpoint loader expects this package's metadata. Retrain using the provided commands.

### Verified in this release

Tested on Python 3.13.5, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, NumPy 2.3.5, OpenCV 4.13.0, Pillow 12.3.0. Four automated unit tests passed, covering annotation/mask creation, disjoint splits and paired augmentation, known metric arithmetic, and forward/backward passes for all three model types. All three models completed one-epoch training, checkpoint restoration, held-out evaluation, and image inference on synthetic data. Logs and small example outputs are in `verification/`.

For the quickstart notebook, install Jupyter (`python -m pip install jupyter`) and open `notebooks/quickstart.ipynb` (real-data gallery and optional training). The original research notebook is preserved unchanged for provenance, including machine-specific paths, exploratory cells and historical outputs; it is **not** the supported executable entry point. Its optional dependencies are in `requirements-notebook.txt`. Prefer the CLI or quickstart notebook for new experiments.

## Limitations and references

- U-Net masks are rectangular targets derived from annotations; they do not establish precise defect contours or object detection mAP.
- The original 500-image evaluation set contains no clean images and is defect-rich. High classification recall alone can hide overprediction. Validate on representative clean and defective boards before deployment.
- Resizing to 224 pixels may miss small defects; larger inputs or patch-based approaches can be investigated.
- Reports are template-based decision support, not a qualified inspection or release decision.
- [Original repository](https://github.com/esimmons241/ECE_4990_Final), [DeepPCB](https://github.com/tangsanli5201/DeepPCB), [PyTorch](https://pytorch.org/).
- Source project: Fardin Hossain Tanmoy et al., *PCB Defect Detection using Deep Learning* (2025), [pcb-defect-detection](https://github.com/fardinhossain007/pcb-defect-detection).
