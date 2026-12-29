"""Per-instance LMO trajectory output. All translations and diameters are in metres."""

import csv
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile
from zlib import error as CompressionError

import numpy as np


class LmoTrajectoryWriter:
    def __init__(self, directory, reader, frame_indices, est, detect_type, reconstructed):
        self.root = Path(directory).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.scene_id = reader.get_video_id()
        self.names = dict(reader.ob_id_to_names)
        self.names[5] = "can"  # The reader calls this LM-O object water_pour.
        info = Path(reader.base_dir) / "scene_gt_info.json"
        self.visibility = json.loads(info.read_text()) if info.is_file() else {}
        self.num_iters = 5
        config = {
            "format_version": 1, "scene_id": self.scene_id,
            "scene_dir": str(Path(reader.base_dir).resolve()),
            "frame_ids": [int(reader.id_strs[i]) for i in frame_indices],
            "obj_ids": list(reader.ob_ids), "detect_type": detect_type,
            "reconstructed_mesh": bool(reconstructed), "num_iters": self.num_iters,
            "refiner": est.refiner.run_name, "scorer": est.scorer.run_name,
            "pose_history": "centered mesh to camera, initial + each iteration, metres",
            "original_cad_pose": "pose_history @ tf_to_centered_mesh",
            "scores": "ScorePredictor output before sorting, indexed by pose_ids",
        }
        config_path = self.root / "config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError(f"Different trajectory run in {self.root}. Use a new --trajectory_dir.")
        else:
            if (self.root / "index.csv").exists() or (self.root / "linemod_occ_res.yml").exists():
                raise FileExistsError(f"Existing output in {self.root}. Use a new --trajectory_dir.")
            config_path.write_text(json.dumps(config, indent=2) + "\n")

        # Rebuild the index on each run, including validated cached results.
        self.index = self.root / "index.csv"
        with self.index.open("w", newline="") as stream:
            csv.writer(stream).writerow(["scene_id", "frame_id", "obj_id", "status", "file"])
        logging.info("LMO trajectories: %d frames, %d objects, output %s",
                     len(frame_indices), len(reader.ob_ids), self.root)

    def path(self, obj_id, frame_id):
        return self.root / f"{obj_id:06d}_{self.names[obj_id]}" / f"{frame_id:06d}.npz"

    def record(self, obj_id, frame_id, status):
        filename = self.path(obj_id, frame_id).relative_to(self.root) if status == "success" else ""
        with self.index.open("a", newline="") as stream:
            csv.writer(stream).writerow([self.scene_id, frame_id, obj_id, status, filename])

    def cached_pose(self, obj_id, frame_id):
        path = self.path(obj_id, frame_id)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                n = int(data["num_poses"])
                best = int(data["best_id"])
                if (int(data["scene_id"]) == self.scene_id and int(data["obj_id"]) == obj_id
                        and int(data["frame_id"]) == frame_id and 0 <= best < n
                        and data["pose_history"].shape == (self.num_iters + 1, n, 4, 4)
                        and data["scores"].shape == (n,) and data["best_pose"].shape == (4, 4)):
                    return data["best_pose"]
        except (OSError, ValueError, KeyError, EOFError, BadZipFile, CompressionError):
            pass
        logging.warning("Recomputing incomplete trajectory %s", path)
        return None

    def save(self, reader, obj_id, frame_id, mask, est, trajectory, pose):
        path = self.path(obj_id, frame_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        history = np.asarray(trajectory["pose_history"], dtype=np.float32)
        scores = np.asarray(trajectory["scores"], dtype=np.float32)
        n = history.shape[1]
        if history.shape != (self.num_iters + 1, n, 4, 4) or scores.shape != (n,):
            raise ValueError(f"Inconsistent trajectory for {path}")
        if shutil.disk_usage(self.root).free < history.nbytes + 1024 * 1024:
            raise OSError(f"Insufficient free space for {path}")

        # Match get_mask/get_gt_pose's first occurrence of this object in scene_gt.
        key = str(frame_id)
        gt_idx = next((i for i, gt in enumerate(reader.scene_gt[key]) if gt["obj_id"] == obj_id), None)
        info = self.visibility.get(key, [])
        visible = info[gt_idx].get("visib_fract", np.nan) if gt_idx is not None and gt_idx < len(info) else np.nan
        bop_diameter = reader.symmetry_info_table[obj_id].get("diameter", np.nan) / 1000
        transform = np.eye(4, dtype=np.float32)
        transform[:3, 3] = -est.model_center
        if not (np.isfinite(history).all() and np.isfinite(scores).all()):
            self.record(obj_id, frame_id, "nonfinite")
            return
        # Verify candidate order and the CAD frame conversion before writing.
        best = int(trajectory["best_id"])
        if not (0 <= best < n and scores[best] == scores.max()
                and np.allclose(history[-1, best] @ transform, pose, atol=1e-5)):
            raise ValueError(f"Best pose does not match the stored trajectory for {path}")

        # Same-directory rename prevents a partial write from looking complete.
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                np.savez_compressed(
                    tmp, scene_id=np.int32(self.scene_id), frame_id=np.int32(frame_id),
                    obj_id=np.int32(obj_id), num_poses=np.int32(n), num_iters=np.int32(self.num_iters),
                    pose_ids=np.arange(n, dtype=np.int32), pose_history=history,
                    scores=scores, best_id=np.int32(best),
                    best_pose=np.asarray(pose, dtype=np.float32),
                    gt_pose=np.asarray(est.gt_pose, dtype=np.float32), gt_valid=gt_idx is not None,
                    K=np.asarray(reader.K, dtype=np.float32), diameter=np.float32(est.diameter),
                    bop_diameter=np.float32(bop_diameter),
                    model_center=np.asarray(est.model_center, dtype=np.float32),
                    tf_to_centered_mesh=transform, visib_fract=np.float32(visible),
                    mask_area=np.int32(np.count_nonzero(mask)),
                    valid_depth_ratio=np.float32(trajectory["valid_depth_ratio"]),
                )
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        self.record(obj_id, frame_id, "success")
