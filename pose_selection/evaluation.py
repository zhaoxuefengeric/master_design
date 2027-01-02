"""BOP post-inference diagnostics. All point clouds and translations are in metres."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree


def evaluation_vertices(source, obj, mesh):
    if source is None:
        return np.asarray(mesh.vertices, dtype=np.float64)
    import trimesh
    filename = f"obj_{obj:06d}.ply"
    path = Path(source)
    if path.is_dir():
        raw = (path/filename).read_bytes()
    else:
        with ZipFile(path) as archive:
            raw = archive.read("models_eval/"+filename)
    model = trimesh.load(BytesIO(raw), file_type="ply", process=False)
    return np.asarray(model.vertices, dtype=np.float64) / 1000.


class PoseMetric:
    """Test ADD or directed ADD-S < 0.1D for the ScoreNet winner and its set."""
    def __init__(self, xyz, diameter, symmetric):
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.limit = .1 * diameter
        self.symmetric = symmetric
        self.center = self.xyz.mean(0)
        centered = self.xyz-self.center
        self.cov = centered.T @ centered / len(self.xyz)
        if symmetric:
            # Centroids and mean radii provide a cheap bound on mean NN distance.
            _, ids = np.unique(np.floor(self.xyz/(diameter*.06)), axis=0, return_inverse=True)
            ids = ids.ravel()
            sizes = np.bincount(ids)
            self.centers = np.stack([np.bincount(ids,coord)/sizes for coord in self.xyz.T],axis=1)
            self.weights = sizes / len(ids)
            self.radius = np.linalg.norm(self.xyz-self.centers[ids],axis=1).mean()

    def evaluate(self, poses, gt):
        """poses[0] must be the actual ScoreNet winner in original CAD coordinates."""
        poses = np.asarray(poses, dtype=np.float64)
        if not np.isfinite(poses).all() or not np.isfinite(gt).all():
            raise ValueError("Non-finite input to ADD(-S) evaluation")
        rot = poses[:,:3,:3].transpose(0,2,1)
        t = poses[:,None,:3,3]
        if self.symmetric:
            target = self.xyz @ gt[:3,:3].T + gt[:3,3]
            tree = cKDTree(target)
            distances = tree.query(self.centers @ rot + t)[0]
            mean = distances @ self.weights
            bound = self.radius*np.linalg.norm(rot,ord=2,axis=(1,2)) + 1e-12
            correct = mean + bound < self.limit
            unsure = np.abs(mean-self.limit) <= bound
        else:
            # Norm of the mean and RMS bound the mean norm from below and above.
            diff = rot-gt[:3,:3].T
            offset = self.center @ diff + t[:,0]-gt[:3,3]
            lower2 = (offset**2).sum(1)
            upper2 = lower2 + ((self.cov @ diff)*diff).sum((1,2))
            correct = upper2 < self.limit**2
            unsure = ~correct & (lower2 < self.limit**2)
        for i in np.flatnonzero(unsure):
            if self.symmetric:
                d = tree.query(self.xyz @ rot[i]+t[i])[0]
            else:
                d = np.linalg.norm(self.xyz @ diff[i]+t[i]-gt[:3,3], axis=1)
            correct[i] = d.mean() < self.limit
        return int(correct[0]), int(correct.any())


LmoMetric = PoseMetric  # Backwards compatibility for the LM-O analysis scripts.
