"""
Checkpoint utilities for resumable training.
Saves: model, optimizer, scheduler, scaler, epoch, best_metric, RNG, experiment_dir.
"""
import os
import random
import numpy as np
import torch


def get_checkpoint_path(checkpoint_root, experiment_name):
    """Stable path for a given experiment (survives timestamped experiment dirs)."""
    return os.path.join(checkpoint_root, f'{experiment_name}_last.pth')


def save_checkpoint(path, epoch, model, optimizer, scheduler, scaler,
                    best_metric, best_metric_name, experiment_dir,
                    wandb_run_id=None, extra=None):
    """Atomically save a resume checkpoint. Includes W&B run id for continuation."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'

    state = {
        'epoch': int(epoch),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'best_metric': float(best_metric),
        'best_metric_name': str(best_metric_name),
        'experiment_dir': str(experiment_dir),
        'wandb_run_id': wandb_run_id,          # ← NEW
        'rng': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        'extra': extra or {},
    }
    torch.save(state, tmp)
    os.replace(tmp, path)
    print(f'[CHECKPOINT] Saved @ epoch {epoch} → {path} | wandb_run_id={wandb_run_id}')


def peek_checkpoint(path):
    """Read checkpoint metadata WITHOUT touching the model (useful before Saver init)."""
    if not os.path.isfile(path):
        return None
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f'[CHECKPOINT] Could not read {path}: {e}')
        return None


def load_checkpoint_into(path, model, optimizer=None, scheduler=None, scaler=None,
                         restore_rng=True):
    """Load all components from checkpoint. Returns the checkpoint dict or None."""
    ckpt = peek_checkpoint(path)
    if ckpt is None:
        return None

    try:
        model.load_state_dict(ckpt['model_state_dict'])
    except Exception as e:
        print(f'[CHECKPOINT] Model state_dict load FAILED: {e}')
        return None

    if optimizer is not None and ckpt.get('optimizer_state_dict'):
        try:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        except Exception as e:
            print(f'[CHECKPOINT] Optimizer load failed (continuing): {e}')

    if scheduler is not None and ckpt.get('scheduler_state_dict'):
        try:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        except Exception as e:
            print(f'[CHECKPOINT] Scheduler load failed (continuing): {e}')

    if scaler is not None and ckpt.get('scaler_state_dict'):
        try:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        except Exception as e:
            print(f'[CHECKPOINT] GradScaler load failed (continuing): {e}')

    if restore_rng and ckpt.get('rng'):
        rng = ckpt['rng']
        try:
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'])
            if rng.get('cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng['cuda'])
        except Exception as e:
            print(f'[CHECKPOINT] RNG restore failed (continuing): {e}')

    return ckpt