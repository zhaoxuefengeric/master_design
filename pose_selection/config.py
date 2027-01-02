"""Load and validate the first-round ablation matrix."""
import math
import re
from pathlib import Path

import yaml


def add_ablation_args(parser, dataset):
    parser.add_argument("--config", help=f"Ablation YAML (default: param/{dataset}.yaml)")
    parser.add_argument("--experiment", help="all or a group name, e.g. soft_16")
    parser.add_argument("--num_frames", type=int, help="Total images across scenes, -1 for all")
    parser.add_argument("--output_dir", help="Override the ablation output root")
    parser.add_argument("--eval_models", help="BOP models_eval directory or models ZIP")


def parse_ablation(parser, opt, dataset):
    if not (opt.config or opt.experiment):
        if opt.output_dir or opt.eval_models or opt.num_frames is not None:
            parser.error("--num_frames, --output_dir and --eval_models require --experiment or --config")
        return None
    if opt.use_reconstructed_mesh:
        parser.error("First-round ablation requires CAD meshes (--use_reconstructed_mesh 0)")
    path = opt.config or Path(__file__).resolve().parents[1] / "param" / f"{dataset}.yaml"
    try:
        return load_config(path, opt.experiment or "all", opt.num_frames, opt.output_dir)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        parser.error(f"Invalid ablation configuration: {exc}")


def load_config(path, experiment="all", num_frames=None, output_dir=None):
    with Path(path).open(encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    if not isinstance(cfg, dict):
        raise ValueError("Expected a YAML mapping")
    if num_frames is not None:
        cfg["num_frames"] = num_frames
    if output_dir is not None:
        cfg["output_dir"] = output_dir
    n = cfg["initial_candidates"]
    if type(n) is not int or n < 2:
        raise ValueError("initial_candidates must be an integer >= 2")
    frames = cfg["num_frames"]
    if type(frames) is not int or (frames < 1 and frames != -1):
        raise ValueError("num_frames must be positive or -1")
    if type(cfg["warmup_instances"]) is not int or cfg["warmup_instances"] < 0:
        raise ValueError("warmup_instances must be a nonnegative integer")
    for key in ("strength", "sigma_rotation_deg", "sigma_translation_ratio"):
        value = cfg["suppression"][key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (value == 0 and key != "strength")):
            raise ValueError(f"Invalid suppression.{key}")
    groups = cfg["experiments"]
    if not isinstance(groups, dict) or not groups or "all" in groups:
        raise ValueError("Provide named experiments. 'all' is reserved.")
    if experiment != "all":
        if experiment not in groups:
            raise ValueError(f"Unknown experiment {experiment}. Choose all or {', '.join(groups)}")
        cfg["experiments"] = {experiment: groups[experiment]}
    for name, group in cfg["experiments"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Experiment names must contain only letters, digits, underscores or hyphens")
        if group["method"] not in ("delta_r", "soft_pose"):
            raise ValueError(f"{name}: unknown method")
        schedule = group["keep_after_iteration"]
        if (not isinstance(schedule, list) or not schedule
                or any(type(k) is not int or k < 1 or k > n for k in schedule)
                or len(set(schedule)) != 1):
            raise ValueError(f"{name}: first-round only. Repeat a fixed K from 1 to {n} for every iteration.")
    return cfg
