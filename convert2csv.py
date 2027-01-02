"""Convert one FoundationPose YAML or a directory of ablation runs to BOP CSV."""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml


RESULT_FILES = {"linemod_occ_res.yml", "ycbv_res.yml", "tless_res.yml", "icbin_res.yml"}


def arr2str(x):
    return " ".join(map(str, x.ravel().tolist()))


def convert(source, output):
    with source.open(encoding="utf-8-sig") as stream:
        results = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    rows = []
    for scene, frames in results.items():
        for frame, objects in frames.items():
            for obj, matrix in objects.items():
                poses = np.asarray(matrix, dtype=float)
                if poses.shape == (4, 4):
                    poses = poses[None]
                if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses)
                        or not np.isfinite(poses).all()):
                    raise ValueError(f"{source}: invalid pose at {scene}/{frame}/{obj}")
                # Multi-instance YAML is ordered by mask area. Give BOP an
                # explicit ranking when n_top is less than the proposal count.
                for rank, pose in enumerate(poses, 1):
                    rows.append((int(scene), int(frame), int(obj), 1.0/rank,
                                 arr2str(pose[:3, :3]), arr2str(pose[:3, 3] * 1000), 1.0))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("scene_id", "im_id", "obj_id", "score", "R", "t", "time"))
        writer.writerows(rows)
    print(f"{source} -> {output} ({len(rows)} poses)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True, type=Path,
                        help="YAML file or directory containing experiment results")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("-o", "--output", type=Path, help="Full CSV path for a single input file")
    dest.add_argument("--output-dir", "--output_dir", type=Path,
                      help="Output folder. CSVs are named after the experiment folders.")
    args = parser.parse_args()
    if args.input.is_dir():
        if args.output:
            parser.error("Directory input requires --output-dir")
        files = sorted(p for p in args.input.rglob("*_res.yml") if p.name in RESULT_FILES)
        if not files:
            parser.error(f"No supported pose results found under {args.input}")
    elif args.input.is_file():
        files = [args.input]
    else:
        parser.error(f"Input does not exist: {args.input}")

    jobs = {}
    for source in files:
        name = source.resolve().parent.name if source.name in RESULT_FILES else source.stem
        output = args.output or args.output_dir / f"{name}.csv"
        if output.suffix.lower() != ".csv" or output.resolve() == source.resolve():
            parser.error("Choose a separate .csv output file")
        if output in jobs:
            parser.error(f"Duplicate output {output} for {jobs[output]} and {source}. "
                         "Use separate input folders or specify individual filenames with -o.")
        jobs[output] = source
    for output, source in jobs.items():
        convert(source, output)


if __name__ == "__main__":
    main()

