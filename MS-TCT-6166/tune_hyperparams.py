"""
Hyperparameter tuning for MS-TCT using Optuna.

Each trial trains MS-TCT with a sampled hyperparameter configuration, saves
outputs under tune_runs/trial_<n>/, and scores the resulting best.pkl using
the same metrics as Evaluation.py.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import optuna

from Evaluation import evaluate_pkl


def parse_args():
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for MS-TCT')
    parser.add_argument('-rgb_root', type=str, required=True, help='Path to RGB I3D features')
    parser.add_argument('-n_trials', type=int, default=10, help='Number of Optuna trials')
    parser.add_argument('-epoch', type=int, default=50, help='Epochs per trial')
    parser.add_argument('-study_name', type=str, default='mstct_charades', help='Optuna study name')
    parser.add_argument('-storage', type=str, default=None, help='Optuna storage URL (e.g. sqlite:///tune.db)')
    parser.add_argument('-output_root', type=str, default='./tune_runs', help='Root directory for trial outputs')
    parser.add_argument('-gt_file', type=str, default='./data/charades.json', help='Ground-truth annotations')
    parser.add_argument('-metric', type=str, default='frame_map',
                        choices=['frame_map', 'sampled_frame_map', 'conditional_map_t0'],
                        help='Metric to maximize')
    parser.add_argument('-dry_run', action='store_true', help='Print sampled configs without training')
    parser.add_argument('-final_train', action='store_true',
                        help='After tuning, train once more with the best hyperparameters')
    parser.add_argument('-final_epoch', type=int, default=None,
                        help='Epochs for the final training run (default: same as -epoch)')
    parser.add_argument('-final_output_dir', type=str, default=None,
                        help='Output directory for final training (default: <output_root>/final_run)')
    parser.add_argument('-final_train_only', action='store_true',
                        help='Skip tuning and run final training from an existing best_trial.json')
    parser.add_argument('-best_trial_json', type=str, default=None,
                        help='Path to best_trial.json for -final_train_only (default: <output_root>/best_trial.json)')
    return parser.parse_args()


def build_train_command(trial_dir, hyperparams, rgb_root, epoch):
    cmd = [
        sys.executable, 'train.py',
        '-dataset', 'charades',
        '-mode', 'rgb',
        '-model', 'MS_TCT',
        '-train', 'True',
        '-rgb_root', rgb_root,
        '-comp_info', 'False',
        '-epoch', str(epoch),
        '-output_dir', str(trial_dir),
        '-lr', str(hyperparams['lr']),
        '-batch_size', str(hyperparams['batch_size']),
        '-num_clips', str(hyperparams['num_clips']),
        '-skip', str(hyperparams.get('skip', 0)),
        '-alpha_l', str(hyperparams['alpha_l']),
        '-beta_l', str(hyperparams['beta_l']),
        '-unisize', str(hyperparams.get('unisize', 'True')),
    ]
    # optional recipe settings; older best_trial.json files may not have them,
    # in which case train.py's defaults apply
    for key in ('weight_decay',):
        if key in hyperparams:
            cmd += ['-' + key, str(hyperparams[key])]
    return cmd


def sample_hyperparameters(trial):
    # 'skip' (unused by the data loader) and 'unisize' (padding is masked out, so it
    # only affects speed) are not searched; build_train_command uses fixed values.
    return {
        'lr': trial.suggest_float('lr', 1e-5, 5e-4, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [16, 32]),
        'num_clips': trial.suggest_categorical('num_clips', [128, 256]),
        'alpha_l': trial.suggest_float('alpha_l', 0.5, 1.5),
        'beta_l': trial.suggest_float('beta_l', 0.01, 0.15),
        'weight_decay': trial.suggest_float('weight_decay', 1e-3, 1e-1, log=True),
    }


def run_training(cmd, trial_dir):
    trial_dir.mkdir(parents=True, exist_ok=True)
    log_path = trial_dir / 'train.log'
    with open(log_path, 'w', encoding='utf-8') as log_file:
        process = subprocess.run(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=Path(__file__).resolve().parent,
            check=False,
        )
    if process.returncode != 0:
        raise RuntimeError(f'training failed with exit code {process.returncode}; see {log_path}')
    return log_path


def create_objective(args):
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        hyperparams = sample_hyperparameters(trial)
        trial_dir = output_root / f'trial_{trial.number}'
        if trial_dir.exists():
            shutil.rmtree(trial_dir)

        cmd = build_train_command(trial_dir, hyperparams, args.rgb_root, args.epoch)
        trial.set_user_attr('command', ' '.join(cmd))
        trial.set_user_attr('trial_dir', str(trial_dir))

        if args.dry_run:
            print('DRY RUN trial', trial.number, hyperparams)
            return 0.0

        run_training(cmd, trial_dir)

        summary_path = trial_dir / 'training_summary.json'
        if not summary_path.exists():
            raise FileNotFoundError(f'missing training summary: {summary_path}')

        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)

        best_pkl = summary.get('best_pkl_path')
        if not best_pkl or not os.path.exists(best_pkl):
            best_pkl = trial_dir / 'save_logit' / 'best.pkl'
        if not os.path.exists(best_pkl):
            raise FileNotFoundError(f'missing best.pkl for trial {trial.number}')

        best_model = summary.get('best_model_path')
        if not best_model or not os.path.exists(best_model):
            fallback_model = trial_dir / 'save_model' / 'best.pt'
            best_model = str(fallback_model) if fallback_model.exists() else None

        metrics = evaluate_pkl(best_pkl, gt_file=args.gt_file, verbose=False)
        metrics_path = trial_dir / 'eval_metrics.json'
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)

        trial.set_user_attr('best_pkl_path', metrics['pkl_path'])
        trial.set_user_attr('best_model_path', best_model)
        trial.set_user_attr('frame_map', metrics['frame_map'])
        trial.set_user_attr('sampled_frame_map', metrics['sampled_frame_map'])
        trial.set_user_attr('training_best_val_map', summary.get('best_val_map'))

        score = metrics[args.metric]
        print(f'Trial {trial.number} {args.metric}={score:.4f} params={hyperparams}')
        return score

    return objective


def save_best_trial(study, output_root, metric_name):
    try:
        best = study.best_trial
    except ValueError:
        # Optuna raises ValueError when no trial completed successfully
        print('No completed trials (all failed?); nothing to save. Check trial train.log files.')
        return None
    result = {
        'metric': metric_name,
        'best_value': best.value,
        'best_params': best.params,
        'best_trial_number': best.number,
        'best_trial_dir': best.user_attrs.get('trial_dir'),
        'best_pkl_path': best.user_attrs.get('best_pkl_path'),
        'best_model_path': best.user_attrs.get('best_model_path'),
    }
    result_path = Path(output_root) / 'best_trial.json'
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    best_pkl = best.user_attrs.get('best_pkl_path')
    if best_pkl and os.path.exists(best_pkl):
        shutil.copy2(best_pkl, Path(output_root) / 'best.pkl')

    best_model = best.user_attrs.get('best_model_path')
    if best_model and os.path.exists(best_model):
        shutil.copy2(best_model, Path(output_root) / 'best.pt')

    print('Best trial:', best.number)
    print('Best value:', best.value)
    print('Best params:', best.params)
    print('Best pkl:', best.user_attrs.get('best_pkl_path'))
    print('Best model (.pt):', best_model)
    print('Saved summary to:', result_path)
    return result


def load_best_trial_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if 'best_params' not in data:
        raise KeyError(f'missing best_params in {path}')
    return data


def run_final_training(rgb_root, hyperparams, output_dir, epoch, gt_file, metric):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)

    cmd = build_train_command(output_dir, hyperparams, rgb_root, epoch)
    print('Starting final training with best hyperparameters:')
    print(' '.join(cmd))
    run_training(cmd, output_dir)

    summary_path = output_dir / 'training_summary.json'
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    best_pkl = summary.get('best_pkl_path') or str(output_dir / 'save_logit' / 'best.pkl')
    if not os.path.exists(best_pkl):
        raise FileNotFoundError(f'missing final best.pkl at {best_pkl}')

    best_model = summary.get('best_model_path') or str(output_dir / 'save_model' / 'best.pt')
    if not os.path.exists(best_model):
        raise FileNotFoundError(f'missing final best.pt at {best_model}')

    metrics = evaluate_pkl(best_pkl, gt_file=gt_file, verbose=True)
    metrics_path = output_dir / 'eval_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    result = {
        'hyperparameters': hyperparams,
        'epochs': epoch,
        'output_dir': str(output_dir),
        'best_pkl_path': metrics['pkl_path'],
        'best_model_path': best_model,
        'training_best_val_map': summary.get('best_val_map'),
        'eval_metrics': metrics,
    }
    result_path = output_dir / 'final_run_summary.json'
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f'Final training complete. {metric}={metrics[metric]:.4f}')
    print('Final run summary:', result_path)
    print('Final best pkl:', best_pkl)
    return result


def main():
    args = parse_args()
    if not os.path.exists(args.gt_file):
        # evaluate_pkl runs in-process, so a relative gt_file resolves against the
        # launch directory; fall back to the script directory (where train.py runs)
        candidate = Path(__file__).resolve().parent / args.gt_file
        if candidate.exists():
            args.gt_file = str(candidate)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    best_result = None
    if args.final_train_only:
        best_trial_path = Path(args.best_trial_json or output_root / 'best_trial.json')
        best_result = load_best_trial_json(best_trial_path)
        print('Loaded best hyperparameters from:', best_trial_path)
    else:
        study_kwargs = {
            'study_name': args.study_name,
            'direction': 'maximize',
        }
        if args.storage:
            study_kwargs['storage'] = args.storage
            study_kwargs['load_if_exists'] = True

        study = optuna.create_study(**study_kwargs)
        objective = create_objective(args)
        study.optimize(
            objective,
            n_trials=args.n_trials,
            catch=(RuntimeError, FileNotFoundError),
        )
        best_result = save_best_trial(study, args.output_root, args.metric)

    if (args.final_train or args.final_train_only) and not args.dry_run:
        if best_result is None:
            raise RuntimeError('No best trial result available for final training')

        final_epoch = args.final_epoch if args.final_epoch is not None else args.epoch
        final_output_dir = args.final_output_dir or str(output_root / 'final_run')
        final_result = run_final_training(
            rgb_root=args.rgb_root,
            hyperparams=best_result['best_params'],
            output_dir=final_output_dir,
            epoch=final_epoch,
            gt_file=args.gt_file,
            metric=args.metric,
        )

        final_pkl = final_result['best_pkl_path']
        if os.path.exists(final_pkl):
            shutil.copy2(final_pkl, output_root / 'final_best.pkl')

        final_model = final_result['best_model_path']
        if final_model and os.path.exists(final_model):
            shutil.copy2(final_model, output_root / 'final_best.pt')

        best_result['final_run'] = final_result
        result_path = output_root / 'best_trial.json'
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(best_result, f, indent=2)
        print('Updated:', result_path)
        print('Copied final best pkl to:', output_root / 'final_best.pkl')
        print('Copied final best model to:', output_root / 'final_best.pt')


if __name__ == '__main__':
    main()
