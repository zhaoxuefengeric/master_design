"""Run independent first-round ablations on shared BOP scene inputs."""
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from .evaluation import PoseMetric, evaluation_vertices
from .first_round import FirstRoundSelector, sample_ids


def summarize(rows, name, group, initial, obj="all"):
    valid = [r for r in rows if r["status"] == "ok"]
    timed = [r for r in valid if not r["warmup"]]
    schedule = group["keep_after_iteration"]
    return dict(experiment=name, obj=obj, method=group["method"], k=schedule[0],
                refiner_samples=initial+sum(schedule[:-1]), attempted=len(rows), valid=len(valid),
                coverage_pct=100*sum(r["covered"] for r in valid)/len(valid) if valid else None,
                top1_pct=100*sum(r["top1"] for r in valid)/len(valid) if valid else None,
                timed=len(timed), mean_ms=np.mean([r["ms"] for r in timed]) if timed else None,
                peak_allocated_mib=max((r["peak_mib"] for r in timed),default=None))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_dataset(dataset, root, reader_type, est, cfg, eval_models=None):
    """Sample the concatenated scene list once, not N frames per scene."""
    split = "test_primesense" if dataset == "tless" else "test"
    directory = Path(root).expanduser() / split
    scenes = sorted(p for p in directory.glob("*") if p.is_dir() and p.name.isdigit())
    # Use the reader's actual image list, including sparse BOP keyframe IDs.
    options = {"zfar": 1.5} if dataset == "ycbv" else {}
    readers = [reader_type(p.as_posix(), **options) for p in scenes]
    total = sum(len(r.id_strs) for r in readers)
    if not total:
        raise ValueError(f"No scene images found in {directory}")
    count = cfg["num_frames"]
    indices = np.linspace(0, total-1, count, dtype=int) if 0 < count < total else np.arange(total)
    batches = []
    offset = 0
    for reader in readers:
        stop = offset + len(reader.id_strs)
        selected = indices[(indices >= offset) & (indices < stop)] - offset
        if len(selected):
            batches.append((reader, selected.tolist()))
        offset = stop
    return run_groups(dataset, batches, est, cfg, eval_models)


def _infer(reader, i, obj, color, depth, mask, gt, est, selector, metric, row,
           completed, warmup_instances):
    K = reader.get_K(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pose = est.register(K=K, rgb=color, depth=depth, ob_mask=mask, ob_id=obj, selector=selector)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter()-start)*1000.
    peak = torch.cuda.max_memory_allocated()/(1024**2)
    if selector.kept_ids is None:
        row["status"] = "invalid_depth"
    else:
        # est.poses is ScoreNet-sorted, kept_ids is pre-ScoreNet.
        poses = (est.poses @ est.get_tf_to_centered_mesh()).detach().cpu().numpy()
        if not np.allclose(poses[0],pose,atol=1e-5):
            raise RuntimeError("ScoreNet winner differs from returned pose")
        top1,covered = metric.evaluate(poses,gt)
        kept = selector.kept_ids.cpu().tolist()
        row.update(status="ok",covered=covered,top1=top1,ms=elapsed,peak_mib=peak,
                   warmup=int(completed<warmup_instances),
                   kept_grid_ids=json.dumps(kept),best_grid_id=kept[int(est.best_id.item())],
                   best_pose=json.dumps(pose.tolist()))
    return pose


def _instances(batches):
    """Index by object to load a mesh just once. GT indices identify masks."""
    jobs = {}
    for reader, indices in batches:
        if reader.scene_gt is None:
            raise ValueError(f"GT poses and mask_visib required in {reader.base_dir}")
        for i in indices:
            by_obj = {}
            for gt_id, obj in enumerate(reader.get_instance_ids_in_image(i)):
                by_obj.setdefault(int(obj), []).append(gt_id)
            for obj, gt_ids in by_obj.items():
                jobs.setdefault(obj, []).append((reader, i, gt_ids))
    if not jobs:
        raise ValueError("No annotated objects in the selected frames")
    return jobs


def run_groups(dataset, batches, est, cfg, eval_models=None):
    """Share loaded networks, mesh and image only. Each method runs registration anew."""
    jobs = _instances(batches)
    first = batches[0][0]
    models = Path(first.get_gt_mesh_file(first.ob_ids[0])).resolve().parent
    if eval_models is None:
        roots = (models.parent, Path(first.base_dir).resolve().parent.parent)
        eval_models = next((p/"models_eval" for p in roots if (p/"models_eval").is_dir()), None)
    if eval_models is not None:
        eval_models = str(Path(eval_models).expanduser().resolve())
    out = Path(cfg["output_dir"]).expanduser()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"{dataset} output: {out.resolve()}", flush=True)
    initial = cfg["initial_candidates"]
    groups = cfg["experiments"]
    frames = {r.get_video_id(): [int(r.id_strs[i]) for i in indices] for r, indices in batches}
    meta = dict(cfg, dataset=dataset, mask="mask_visib", grid_size=len(est.rot_grid),
                initial_ids=sample_ids(len(est.rot_grid), initial).tolist(),
                scene_dirs={r.get_video_id(): str(r.base_dir) for r, _ in batches},
                frame_ids=frames, models=str(models), eval_models=str(eval_models or models),
                refiner=est.refiner.run_name, scorer=est.scorer.run_name, debug=est.debug,
                device=torch.cuda.get_device_name())
    if dataset == "lmo":
        meta.update(scene_dir=str(first.base_dir), frame_ids=frames[first.get_video_id()])
    (out/"config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    stats = {name: [] for name in groups}
    completed = {name: 0 for name in groups}
    predictions = {name: {} for name in groups}
    for name in groups:
        (out/name).mkdir()
    fields = ["experiment","scene","frame","obj","status","covered","top1","warmup","ms",
              "peak_mib","kept_grid_ids","best_grid_id","best_pose"]
    if dataset != "lmo":
        fields.append("gt_id")
    by_object = []
    with (out/"instances.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for obj in sorted(jobs):
            mesh = first.get_gt_mesh(obj)
            est.reset_object(model_pts=mesh.vertices.copy(), model_normals=mesh.vertex_normals.copy(),
                             symmetry_tfs=first.symmetry_tfs[obj], mesh=mesh)
            info = first.symmetry_info_table[obj]
            selectors = {name: FirstRoundSelector(cfg, group, info, est.rot_grid)
                         for name, group in groups.items()}
            symmetric = bool(info.get("symmetries_discrete") or info.get("symmetries_continuous"))
            metric = PoseMetric(evaluation_vertices(eval_models, obj, mesh),
                                info["diameter"]/1000., obj in (10,11) if dataset == "lmo" else symmetric)
            for reader, i, gt_ids in jobs[obj]:
                scene, frame = reader.get_video_id(), str(reader.id_strs[i])
                gt_poses = reader.get_gt_poses(i, obj)
                masks = [reader.get_mask(i, obj, gt_id=j) for j in gt_ids]
                color = depth = None
                # Order same-class instances by visible area, without consulting pose errors.
                order = sorted(range(len(masks)), key=lambda j: -np.count_nonzero(masks[j]))
                frame_results = {name: [] for name in groups}
                for j in order:
                    mask = masks[j]
                    usable = mask is not None and mask.any()
                    if usable and color is None:
                        color, depth = reader.get_color(i), reader.get_depth(i)
                    for name, selector in selectors.items():
                        row = dict(experiment=name, scene=scene, frame=int(frame), obj=obj)
                        if dataset != "lmo":
                            row["gt_id"] = gt_ids[j]
                        if not usable:
                            row["status"] = "mask_missing" if mask is None else "mask_empty"
                            pose = np.eye(4)
                        else:
                            pose = _infer(reader, i, obj, color, depth, mask, gt_poses[j], est,
                                          selector, metric, row, completed[name], cfg["warmup_instances"])
                            completed[name] += int(row["status"] == "ok")
                        frame_results[name].append(pose.tolist())
                        writer.writerow(row)
                        stats[name].append({k: row[k] for k in ("obj","status","top1","covered","warmup","ms","peak_mib")
                                            if k in row})
                for name, poses in frame_results.items():
                    objects = predictions[name].setdefault(scene, {}).setdefault(frame, {})
                    objects[obj] = poses[0] if len(poses) == 1 else poses
                fp.flush()
            for name, group in groups.items():
                rows = [r for r in stats[name] if r["obj"] == obj]
                by_object.append(summarize(rows, name, group, initial, obj))
            write_csv(out/"per_object.csv", by_object)
            summary = [summarize(stats[name], name, group, initial) for name, group in groups.items()]
            write_csv(out/"summary.csv", summary)
            print(f"Finished object {obj}: {completed}", flush=True)
    filename = "linemod_occ_res.yml" if dataset == "lmo" else f"{dataset}_res.yml"
    for name, scenes in predictions.items():
        with (out/name/filename).open("w", encoding="utf-8") as stream:
            for scene in sorted(scenes):
                yaml.safe_dump({scene: scenes[scene]}, stream)
    print((out/"summary.csv").read_text(encoding="utf-8"), flush=True)
    return out
