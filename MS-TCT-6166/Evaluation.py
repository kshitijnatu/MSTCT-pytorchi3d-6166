import warnings
import os

# Ignore the specific sklearn and torch noise
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
# This specifically stops sklearn's "UndefinedMetricWarning"
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning,ignore::UndefinedMetricWarning"

import argparse
import json
import pickle
from apmeter import APMeter
import numpy as np # type: ignore
from utils import *


def make_gt(gt_file, logits, num_classes=157):
    gt_new = {}
    vid_length = {}
    fps_seg = {}
    with open(gt_file, 'r') as f:
        gt = json.load(f)

    i = 0
    gt_len=0
    for vid in gt.keys():
        if gt[vid]['subset'] != "testing":
            continue
        else:
            gt_len=gt_len+1
    for vid in gt.keys():
        if gt[vid]['subset'] != "testing":
            continue
        if vid not in logits.keys():
            continue
        num_pred = logits[vid].shape[1]

        label = np.zeros((num_pred, num_classes), np.float32)

        fps = float(num_pred / float(gt[vid]['duration']))
        for ann in gt[vid]['actions']:
            for fr in range(0, num_pred, 1):
                if fr / fps > ann[1] and fr / fps < ann[2]:
                    label[fr, ann[0]] = 1
        gt_new[vid]=label
        vid_length[vid]=gt[vid]['duration']
        fps_seg[vid]=fps
        i += 1
    return gt_new,vid_length,fps_seg


def _print_evaluation_results(pkl_path, val_map, sample_val_map, class_aps,
                              prec0, re0, map0, prec20, re20, map20, prec40, re40, map40):
    """Print evaluation metrics in plain language for end users."""
    print('=' * 64)
    print('MS-TCT EVALUATION RESULTS')
    print('=' * 64)
    print(f'Predictions file: {os.path.abspath(pkl_path)}')
    print()

    print('--- Main detection metrics (higher is better) ---')
    print(f'Frame mAP:           {val_map:.2f}%')
    print('  Average precision across all action classes at each video frame.')
    print()
    print(f'Sampled frame mAP:   {sample_val_map:.2f}%')
    print('  Same as above, but each video is subsampled to ~25 frames (Charades')
    print('  benchmark style). Often reported alongside frame mAP.')
    print()

    print('--- Per-class average precision (summary) ---')
    ap_values = 100 * np.asarray(class_aps)
    valid_mask = ap_values >= 0
    if valid_mask.any():
        valid_indices = np.where(valid_mask)[0]
        valid_aps = ap_values[valid_mask]
        best_idx = int(valid_indices[valid_aps.argmax()])
        worst_idx = int(valid_indices[valid_aps.argmin()])
        print(f'  Classes with scores: {len(valid_aps)}')
        print(f'  Mean AP:             {valid_aps.mean():.2f}%')
        print(f'  Best class AP:       {valid_aps.max():.2f}%  (class {best_idx})')
        print(f'  Lowest class AP:     {valid_aps.min():.2f}%  (class {worst_idx})')
    print('  (Full per-class AP array is available when calling evaluate_pkl() in code.)')
    print()

    print('--- Action-conditional metrics (from MLAD paper) ---')
    print('These measure how well the model handles action relationships, not just')
    print('single-action detection. Notation from the paper:')
    print('  c_i = a candidate action we are predicting')
    print('  c_j = a context action that is already known to be present')
    print('  c_i|c_j = "predict c_i given that c_j is present"')
    print()

    print('[Same-frame co-occurrence, t=0]')
    print('When action c_j is happening at the same moment, how well do we detect')
    print('other actions c_i at that same moment?')
    print(f'  Precision: {prec0:.2f}%')
    print(f'  Recall:    {re0:.2f}%')
    print(f'  F1 score:  {get_f1(prec0, re0):.2f}%')
    print(f'  mAP:       {map0:.2f}%')
    print()

    print('[Temporal follow-up, t=20 frames]')
    print('When action c_j occurred in the previous 20 frames, how well do we detect')
    print('action c_i at the current frame?')
    print(f'  Precision: {prec20:.2f}%')
    print(f'  Recall:    {re20:.2f}%')
    print(f'  F1 score:  {get_f1(prec20, re20):.2f}%')
    print(f'  mAP:       {map20:.2f}%')
    print()

    print('[Temporal follow-up, t=40 frames]')
    print('Same as above, but looking back 40 frames instead of 20.')
    print(f'  Precision: {prec40:.2f}%')
    print(f'  Recall:    {re40:.2f}%')
    print(f'  F1 score:  {get_f1(prec40, re40):.2f}%')
    print(f'  mAP:       {map40:.2f}%')
    print('=' * 64)


def evaluate_pkl(pkl_path, gt_file='./data/charades.json', num_classes=157, verbose=True):
    """Evaluate a saved logits pickle and return frame-based mAP metrics."""
    with open(pkl_path, 'rb') as pkl:
        logits = pickle.load(pkl)

    gt_new, _, _ = make_gt(gt_file, logits, num_classes)

    apm = APMeter()
    sampled_apm = APMeter()
    pred_probs = []
    gt_labels = []

    for vid in gt_new.keys():
        logit = np.transpose(logits[vid], (1, 0))
        apm.add(logit, gt_new[vid])
        sampled_25_inference(logit, gt_new[vid], sampled_apm)
        pred_probs.append(logit)
        gt_labels.append(gt_new[vid])

    val_map = 100 * apm.value().mean()
    sample_val_map = 100 * sampled_apm.value().mean()

    prec0, re0, _, map0 = conditional_metric(pred_probs, gt_labels, t=0, avg=True)
    prec20, re20, _, map20 = conditional_metric(pred_probs, gt_labels, t=20, avg=True)
    prec40, re40, _, map40 = conditional_metric(pred_probs, gt_labels, t=40, avg=True)

    metrics = {
        'frame_map': float(val_map),
        'sampled_frame_map': float(sample_val_map),
        'conditional_map_t0': float(map0),
        'conditional_map_t20': float(map20),
        'conditional_map_t40': float(map40),
        'per_class_ap': (100 * apm.value()).tolist(),
        'pkl_path': os.path.abspath(pkl_path),
    }

    if verbose:
        _print_evaluation_results(
            pkl_path, val_map, sample_val_map, apm.value(),
            prec0, re0, map0, prec20, re20, map20, prec40, re40, map40,
        )

    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('-pkl_path', type=str)  # './test.pkl'
    args = parser.parse_args()

    pkl_path = args.pkl_path

    gt_file = './data/charades.json'
    classes = 157

    evaluate_pkl(pkl_path, gt_file=gt_file, num_classes=classes, verbose=True)


