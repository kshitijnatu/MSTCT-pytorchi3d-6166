# [CVPR 2022] MS-TCT 

![](MSTCT_gif.gif)

[[Paper Link](https://openaccess.thecvf.com/content/CVPR2022/papers/Dai_MS-TCT_Multi-Scale_Temporal_ConvTransformer_for_Action_Detection_CVPR_2022_paper.pdf)]

In this repository, we provide an implementation of "MS-TCT: Multi-Scale Temporal ConvTransformer for Action Detection" on **Charades** dataset (Localization setting, i.e., Charades_v1_localize). If you want to train and evaluate MS-TCT, you can follow the following steps. 
For **MultiTHUMOS**, you can follow the training process [here](https://github.com/dairui01/MS-TCT/issues/2). 

## Prepare the I3D feature
Like the previous works (e.g. TGM, PDAN), MS-TCT is built on top of the pre-trained I3D features. Thus, feature extraction is needed before training the network.  
1. Please download the Charades dataset (24 fps version) from this [link](https://prior.allenai.org/projects/charades).
2. Follow this [repository](https://github.com/piergiaj/pytorch-i3d) to extract the snippet-level I3D feature. 

## Dependencies 
Please satisfy the following dependencies to train MS-TCT correctly: 
- pytorch 1.9
- python 3.8 
- pickle5
- scikit-learn
- numpy

## Quick Start
1. Change the _rgb_root_ to the extracted feature path in the _train.py_. 
2. Use `./run_MSTCT_Charades.sh` for training on Charades-RGB. The best logits will be saved automatically in _./save_logit_.
3. Use `python Evaluation.py -pkl_path /best_logit_path/` to evaluate the model with the per-frame mAP and the action-conditional metrics.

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

## Hyperparameter Tuning
Use Optuna to search for training settings that produce the best `best.pkl` logits:

```bash
pip install -r requirements.txt
python tune_hyperparams.py -rgb_root /path/to/rgb/features -n_trials 10 -epoch 50
```

Each trial writes outputs under `./tune_runs/trial_<n>/` (`save_logit/best.pkl`, `save_model/best.pt`, `training_summary.json`). After all trials finish, the best configuration is saved to `./tune_runs/best_trial.json` and the best logits are copied to `./tune_runs/best.pkl`.

### Tune + automatic final training (recommended)
Run hyperparameter search, then train once more with the winning settings (no manual `lr` / `beta_l` / etc.):

```bash
python tune_hyperparams.py \
-rgb_root /path/to/rgb/features \
-n_trials 10 \
-epoch 50 \
-final_train \
-final_epoch 150
```

Outputs:
- `./tune_runs/best_trial.json` — best hyperparameters from search
- `./tune_runs/final_run/` — full training run with those hyperparameters
- `./tune_runs/final_best.pkl` — best logits from the final run (use this for evaluation)

Google Colab example:

```python
!pip install optuna

!python tune_hyperparams.py \
-rgb_root '/content/charades_features' \
-n_trials 10 \
-epoch 50 \
-final_train \
-final_epoch 150 \
-output_root '/content/tune_runs'

!python Evaluation.py -pkl_path /content/tune_runs/final_best.pkl
```

To re-run only the final training from a previous search:

```bash
python tune_hyperparams.py \
-rgb_root /path/to/rgb/features \
-final_train_only \
-final_epoch 150 \
-output_root ./tune_runs
```

Useful options:
- `-metric frame_map` (default), `sampled_frame_map`, or `conditional_map_t0`
- `-storage sqlite:///tune.db` to resume interrupted studies
- `-dry_run` to preview sampled hyperparameters without training
- `-final_output_dir` to customize where the final run is saved

Evaluate the winning logits:
```bash
python Evaluation.py -pkl_path ./tune_runs/final_best.pkl
```

## Remarks
- The network implementation is in _./MSTCT/_ folder. 
- RGB and Optical flow are following the same training process. Both modalities can be added in the logit-level to have the **two-stream** performance (i.e., late fusion). Note that, we mainly focus on the **pure RGB** result in the paper. 
- In practice, we trained MS-TCT with a Tesla V100 GPU to shrink the computation time. But as MS-TCT is not large, GTX 1080 Ti can be sufficient for running the network. 
- For the evaluation metrics: the [standard frame-mAP](https://github.com/piergiaj/super-events-cvpr18/blob/master/apmeter.py) is following the Superevent and [action-conditional metrics](https://github.com/ptirupat/MLAD/blob/main/src/cooccur_metric.py) is following the MLAD.


## Reference
If you find our repo or paper useful, please cite us as
```bibtex
  @inproceedings{dai2022mstct,
    title={{MS-TCT: Multi-Scale Temporal ConvTransformer for Action Detection}},
    author={Dai, Rui and Das, Srijan and Kahatapitiya, Kumara and Ryoo, Michael and Bremond, Francois},
    booktitle={CVPR},
    year={2022}
  }
```
Contact: rui.dai@inria.fr
