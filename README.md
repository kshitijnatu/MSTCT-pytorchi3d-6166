# MS-TCT + I3D for Charades Action Detection

This repository combines:

- [MS-TCT-6166](MS-TCT-6166): the MS-TCT action detection model and training pipeline for Charades
- [pytorch-i3d-6166](pytorch-i3d-6166): I3D feature extraction and Charades fine-tuning utilities

The project implements the method described in the CVPR 2022 paper:

> MS-TCT: Multi-Scale Temporal ConvTransformer for Action Detection

It is designed for Charades localization, using precomputed I3D features as input to the temporal action detection model.

---

## Overview

MS-TCT is a temporal action detection framework built on top of pre-trained I3D features. The workflow is:

1. Download the Charades dataset.
2. Extract per-video or per-segment I3D RGB features using the I3D code in [pytorch-i3d-6166](pytorch-i3d-6166).
3. Train the MS-TCT model on the extracted features using the code in [MS-TCT-6166](MS-TCT-6166).
4. Evaluate the saved logits using the provided evaluation scripts.

This repository focuses primarily on the RGB-only Charades localization setting.

---

## Repository structure

```text
mstct-i3d-6166/
├── README.md
├── MS-TCT-6166/
│   ├── MSTCT/
│   ├── data/
│   ├── apmeter.py
│   ├── Evaluation.py
│   ├── requirements.txt
│   ├── run_MSTCT_Charades.sh
│   ├── train.py
│   ├── tune_hyperparams.py
│   ├── utils.py
│   └── charades_dataloader.py
├── pytorch-i3d-6166/
│   ├── models/
│   ├── charades_dataset.py
│   ├── charades_dataset_full.py
│   ├── extract_features.py
│   ├── train_i3d.py
│   ├── pytorch_i3d.py
│   ├── videotransforms.py
│   └── README.md
└── .git/
```

---

## Requirements

The main training pipeline in [MS-TCT-6166](MS-TCT-6166) expects:

- Python 3.8+
- PyTorch 1.9+
- numpy
- scikit-learn
- optuna >= 3.0.0
- pickle5 (if used in older environments)

Install dependencies from the training repo:

```bash
cd MS-TCT-6166
pip install -r requirements.txt
```

---

## Data preparation

### 1) Download Charades

Download the Charades dataset (24 fps version) from the official project page:

- https://prior.allenai.org/projects/charades

The code expects the Charades annotation file at:

```text
MS-TCT-6166/data/charades.json
```

### 2) Extract I3D features

MS-TCT is built on top of pre-trained I3D snippet features. Feature extraction is required before training.

Use the utilities in [pytorch-i3d-6166](pytorch-i3d-6166) to:

- fine-tune or load the I3D models
- extract per-segment RGB features for Charades
- save them in the format expected by the MS-TCT training script

The referenced I3D repo includes:

- [pytorch-i3d-6166/README.md](pytorch-i3d-6166/README.md)
- [pytorch-i3d-6166/extract_features.py](pytorch-i3d-6166/extract_features.py)
- [pytorch-i3d-6166/train_i3d.py](pytorch-i3d-6166/train_i3d.py)

In practice, the MS-TCT training code uses a feature root directory such as:

```bash
-rgb_root /path/to/rgb/features
```

---

## Quick start: train MS-TCT on Charades

From the [MS-TCT-6166](MS-TCT-6166) directory:

```bash
cd MS-TCT-6166
```

### Option 1: use the provided shell script

```bash
./run_MSTCT_Charades.sh
```

This script configures a typical RGB training run:

```bash
python train.py \
  -dataset charades \
  -mode rgb \
  -model MS_TCT \
  -train True \
  -num_clips 256 \
  -skip 0 \
  -lr 0.0001 \
  -comp_info False \
  -epoch 50 \
  -unisize True \
  -alpha_l 1 \
  -beta_l 0.05 \
  -batch_size 32
```

### Option 2: run directly with explicit arguments

```bash
python train.py \
  -dataset charades \
  -mode rgb \
  -model MS_TCT \
  -train True \
  -rgb_root /path/to/rgb/features \
  -comp_info False \
  -epoch 50 \
  -output_dir ./outputs \
  -lr 0.0001 \
  -batch_size 32 \
  -num_clips 256 \
  -skip 0 \
  -alpha_l 1 \
  -beta_l 0.05 \
  -unisize True
```

### Output files

The training script creates:

- `save_logit/` with saved logits and the best checkpoint
- `save_model/` with model weights
- `training_summary.json` containing the best validation metrics and hyperparameter summary

The best checkpoint is saved as:

```text
<output_dir>/save_logit/best.pkl
<output_dir>/save_model/best.pt
```

---

## Hyperparameter tuning

The repo includes Optuna-based tuning to search a good set of hyperparameters for the Charades RGB setup.

### Example tuning run

```bash
cd MS-TCT-6166
python tune_hyperparams.py \
  -rgb_root /path/to/rgb/features \
  -n_trials 10 \
  -epoch 50
```

This writes results under:

```text
./tune_runs/
├── trial_0/
├── trial_1/
├── ...
├── best_trial.json
├── best.pkl
```

### Final training with tuned parameters

```bash
python tune_hyperparams.py \
  -rgb_root /path/to/rgb/features \
  -n_trials 10 \
  -epoch 50 \
  -final_train \
  -final_epoch 150
```

This saves:

- `./tune_runs/best_trial.json`
- `./tune_runs/final_run/`
- `./tune_runs/final_best.pkl`

### Resume or re-run only final training

```bash
python tune_hyperparams.py \
  -rgb_root /path/to/rgb/features \
  -final_train_only \
  -final_epoch 150 \
  -output_root ./tune_runs
```

Useful tuning flags include:

- `-metric frame_map` (default)
- `-metric sampled_frame_map`
- `-metric conditional_map_t0`
- `-storage sqlite:///tune.db`
- `-dry_run`
- `-final_output_dir`

---

## Evaluation

After training, evaluate the saved logits with:

```bash
cd MS-TCT-6166
python Evaluation.py -pkl_path /path/to/best.pkl
```

The evaluation script reports:

- frame mAP
- sampled frame mAP
- class-wise AP summary
- action-conditional metrics (t = 0, 20, 40 frames)

The default ground-truth file is:

```text
./data/charades.json
```

Example:

```bash
python Evaluation.py -pkl_path ./tune_runs/final_best.pkl
```

---

## Accuracy improvements over the original MS-TCT code

Bug fixes (always on):

- **Heat-map loss no longer mixes samples.** `focal_loss` iterated over the batch and broadcast each video's
  heat-map prediction against the targets of *every* video in the batch. Each video is now scored against its own target.
- **Padding is masked.** Videos (~90 I3D steps on average) are padded to `-num_clips` (256). Padded steps used to
  receive attention and count in the losses. They are now excluded from attention, the temporal convolutions, the
  multi-scale upsampling and both losses, so predictions for real frames do not depend on how much padding a batch has.
- **Test videos are evaluated whole.** They used to be truncated to `-num_clips`, while `Evaluation.py` builds labels over
  the full duration, so long videos were scored against misaligned labels (relevant e.g. for `-num_clips 128`).

Training recipe (new defaults, each can be switched off):

| Flag | Default | Original MS-TCT |
|---|---|---|
| `-optimizer` | `adamw` | `adam` |
| `-weight_decay` | `0.05` (not on biases / LayerNorm) | `0` |
| `-scheduler` | `cosine` (per-step, with warmup) | `plateau` (halve LR on stalled val loss) |
| `-warmup_epochs` | `5` | `0` |
| `-ema_decay` | `0.999` (EMA weights are evaluated and saved) | `0` (off) |
| `-grad_clip` | `1.0` | `0` (off) |

To train with the original recipe (the bug fixes still apply):

```bash
python train.py ... -optimizer adam -weight_decay 0 -scheduler plateau -warmup_epochs 0 -ema_decay 0 -grad_clip 0
```

Other changes: training falls back to CPU when no GPU is present, `-flow_root` and `-load_model` now take effect,
dataset start-up reads only the feature lengths, and the `timm` dependency was removed (it fails to import on current PyTorch).

---

## Main training and evaluation arguments

The training script in [MS-TCT-6166/train.py](MS-TCT-6166/train.py) supports the following important arguments:

- `-mode`: `rgb`, `flow`, or `joint` (for evaluation-style usage)
- `-train`: training mode flag
- `-dataset`: dataset name; default is `charades`
- `-rgb_root`: root directory of extracted RGB I3D features
- `-flow_root`: root directory for flow features if used
- `-lr`: learning rate
- `-epoch`: number of epochs
- `-batch_size`: batch size
- `-num_clips`: clip length / temporal length used by the model
- `-skip`: temporal skip
- `-unisize`: pad videos to the same length
- `-alpha_l`: classification loss weight
- `-beta_l`: heatmap loss weight
- `-output_dir`: directory for logits, model weights, and summary JSON
- `-optimizer`, `-weight_decay`, `-scheduler`, `-warmup_epochs`, `-ema_decay`, `-grad_clip`: training recipe (see above)
- `-load_model`: initialise from a saved `.pt` state dict

---

## Model notes

- The main implementation lives under [MS-TCT-6166/MSTCT](MS-TCT-6166/MSTCT).
- The network is trained on RGB features, although the same concept can be extended to flow and late-fusion two-stream settings.
- The paper’s main reported results are for RGB-only Charades localization.
- The project is not especially large, and a Tesla V100 or GTX 1080 Ti is typically sufficient for experimentation.

---

## Metrics and evaluation setup

The evaluation follows standard Charades localization metrics:

- frame-level mAP, using the Superevent-style implementation in [MS-TCT-6166/apmeter.py](MS-TCT-6166/apmeter.py)
- action-conditional metrics following the MLAD-style formulation for temporal context relationships

These metrics are included in the evaluation output from [MS-TCT-6166/Evaluation.py](MS-TCT-6166/Evaluation.py).

---

## Example end-to-end workflow

```bash
cd MS-TCT-6166

# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare the I3D features with the pytorch-i3d repo
#    (see pytorch-i3d-6166/README.md and extract_features.py)

# 3. Train the model
python train.py \
  -dataset charades \
  -mode rgb \
  -model MS_TCT \
  -train True \
  -rgb_root /path/to/rgb/features \
  -epoch 50 \
  -output_dir ./outputs \
  -lr 0.0001 \
  -batch_size 32 \
  -num_clips 256 \
  -skip 0 \
  -alpha_l 1 \
  -beta_l 0.05 \
  -unisize True

# 4. Evaluate the best logits
python Evaluation.py -pkl_path ./outputs/save_logit/best.pkl
```

---

## Citation

If you use this project or the paper in your research, please cite:

```bibtex
@inproceedings{dai2022mstct,
  title={{MS-TCT: Multi-Scale Temporal ConvTransformer for Action Detection}},
  author={Dai, Rui and Das, Srijan and Kahatapitiya, Kumara and Ryoo, Michael and Bremond, Francois},
  booktitle={CVPR},
  year={2022}
}
```

---

## Contact

Original contact from the project:

- rui.dai@inria.fr

---

## Notes

- This repository is a research codebase and may require adaptation to your environment or dataset layout.
- The Charades dataset must be downloaded separately.
- The I3D feature extraction step is a prerequisite for training the MS-TCT network.
- For the best results, use the recommended setup from the paper and validate the feature extraction path before training.
