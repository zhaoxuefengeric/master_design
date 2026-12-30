"""Run independent first-round ablations on identical LM-O inputs."""
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from .evaluation import LmoMetric, evaluation_vertices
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


def run_ablation(reader, frame_indices, est, cfg, eval_models=None):
    """Share loaded networks, mesh and image only. Each method runs registration anew."""
    if not len(frame_indices):
        raise ValueError(f"No frames under {reader.base_dir}")
    if eval_models is None:
        candidate = Path(reader.get_gt_mesh_file(reader.ob_ids[0])).parent.parent/"models_eval"
        if candidate.is_dir():
            eval_models = str(candidate)
    if eval_models is not None:
        eval_models = str(Path(eval_models).expanduser().resolve())
    out = Path(cfg["output_dir"]).expanduser()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print(f"LM-O output: {out.resolve()}",flush=True)
    if not eval_models:
        print("Using reader CAD vertices for ADD(-S). Use --eval_models for BOP models_eval.",flush=True)
    initial = cfg["initial_candidates"]
    groups = cfg["experiments"]
    meta = dict(cfg,scene_dir=str(reader.base_dir),mask="mask_visib",grid_size=len(est.rot_grid),
                initial_ids=sample_ids(len(est.rot_grid),initial).tolist(),
                frame_ids=[int(reader.id_strs[i]) for i in frame_indices],
                eval_models=str(eval_models or Path(reader.get_gt_mesh_file(reader.ob_ids[0])).parent),
                refiner=est.refiner.run_name,scorer=est.scorer.run_name,debug=est.debug,
                device=torch.cuda.get_device_name())
    (out/"config.yaml").write_text(yaml.safe_dump(meta,sort_keys=False),encoding="utf-8")
    stats = {name:[] for name in groups}
    completed = {name:0 for name in groups}
    # Preserve the standard LM-O result layout for separate server-side evaluation.
    predictions = {name:{} for name in groups}
    scene = int(reader.get_video_id())
    for name in groups:
        (out/name).mkdir()
    fields = ["experiment","scene","frame","obj","status","covered","top1","warmup","ms",
              "peak_mib","kept_grid_ids","best_grid_id","best_pose"]
    by_object = []
    with (out/"instances.csv").open("w",encoding="utf-8",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=fields)
        writer.writeheader()
        for obj in map(int,reader.ob_ids):
            mesh = reader.get_gt_mesh(obj)
            est.reset_object(model_pts=mesh.vertices.copy(), model_normals=mesh.vertex_normals.copy(),
                             symmetry_tfs=reader.symmetry_tfs[obj], mesh=mesh)
            info = reader.symmetry_info_table[obj]
            selectors = {name:FirstRoundSelector(cfg,group,info,est.rot_grid)
                         for name,group in groups.items()}
            metric = LmoMetric(evaluation_vertices(eval_models,obj,mesh),
                               info["diameter"]/1000., obj in (10,11))
            for i in frame_indices:
                frame = int(reader.id_strs[i])
                if obj not in reader.get_instance_ids_in_image(i):
                    continue
                mask = reader.get_mask(i,obj)
                usable = mask is not None and mask.any()
                if usable:
                    color,depth = reader.get_color(i),reader.get_depth(i)
                    gt = reader.get_gt_pose(i,obj)
                for name,selector in selectors.items():
                    row = dict(experiment=name, scene=reader.get_video_id(),frame=frame,obj=obj)
                    if not usable:
                        row["status"] = "mask_missing" if mask is None else "mask_empty"
                        pose = np.eye(4)  # Same fallback as the original LM-O worker.
                    else:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        pose = est.register(K=reader.K,rgb=color,depth=depth,ob_mask=mask,
                                            ob_id=obj,selector=selector)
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
                                       warmup=int(completed[name]<cfg["warmup_instances"]),
                                       kept_grid_ids=json.dumps(kept),best_grid_id=kept[int(est.best_id.item())],
                                       best_pose=json.dumps(pose.tolist()))
                            completed[name] += 1
                    predictions[name].setdefault(str(reader.id_strs[i]), {})[obj] = pose.tolist()
                    writer.writerow(row)
                    stats[name].append({k:row[k] for k in ("obj","status","top1","covered","warmup","ms","peak_mib")
                                        if k in row})
                fp.flush()
            for name,group in groups.items():
                rows = [r for r in stats[name] if r["obj"]==obj]
                by_object.append(summarize(rows,name,group,initial,obj))
            write_csv(out/"per_object.csv",by_object)
            summary = [summarize(stats[name],name,group,initial) for name,group in groups.items()]
            write_csv(out/"summary.csv",summary)
            print(f"Finished object {obj}: {completed}",flush=True)
    for name, frames in predictions.items():
        with (out/name/"linemod_occ_res.yml").open("w",encoding="utf-8") as stream:
            yaml.safe_dump({scene:frames},stream)
    print((out/"summary.csv").read_text(encoding="utf-8"),flush=True)
