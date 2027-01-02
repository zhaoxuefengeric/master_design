"""Compatibility entry point for the original single-scene LM-O experiments."""
from .ablation import run_groups, summarize, write_csv


def run_ablation(reader, frame_indices, est, cfg, eval_models=None):
    if not len(frame_indices):
        raise ValueError(f"No frames under {reader.base_dir}")
    return run_groups("lmo", [(reader, frame_indices)], est, cfg, eval_models)
