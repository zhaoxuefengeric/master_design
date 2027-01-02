"""Device-side first-update selection. Inputs are centered mesh-to-camera poses."""
import math

import numpy as np
import torch


def sample_ids(total, count):
    if total < count:
        raise ValueError(f"Requested {count} initial poses but the rotation grid has only {total}")
    # Match the original offline candidate_labels.npz sampling exactly.
    return np.rint(np.linspace(0, total - 1, count)).astype(np.int64)


def _degrees(trace):
    return torch.acos(((trace - 1) * .5).clamp(-1, 1)) * (180. / math.pi)


class FirstRoundSelector:
    def __init__(self, cfg, group, model_info, grid):
        self.method = group["method"]
        self.schedule = group["keep_after_iteration"]
        self.k = self.schedule[0]
        self.options = cfg["suppression"]
        self.diameter = float(model_info["diameter"]) / 1000.
        if not math.isfinite(self.diameter) or self.diameter <= 0:
            raise ValueError("Expected a positive BOP model diameter in mm")
        self.sym = [torch.as_tensor(s, dtype=torch.float64, device=grid.device).reshape(4, 4)[:3, :3]
                    for s in model_info.get("symmetries_discrete", [])]
        # For BOP symmetry C(axis) @ D, the minimum angular distance over C
        # equals the angle between A @ D.T @ axis and B @ axis.
        self.axes = []
        for continuous in model_info.get("symmetries_continuous", []):
            axis = np.asarray(continuous["axis"], dtype=np.float64).reshape(3)
            norm = np.linalg.norm(axis)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("Invalid continuous symmetry axis")
            axis = torch.as_tensor(axis / norm, device=grid.device)
            self.axes.append((axis, axis))
            self.axes.extend((s.T @ axis, axis) for s in self.sym)
        self.initial_ids = torch.as_tensor(sample_ids(len(grid), cfg["initial_candidates"]),
                                           device=grid.device, dtype=torch.long)
        self.kept_ids = None

    def initialize(self, poses):
        self.kept_ids = None
        return poses.index_select(0, self.initial_ids)

    @torch.inference_mode()
    def __call__(self, before, after):
        if before.shape != after.shape or len(before) != len(self.initial_ids):
            raise ValueError("First round must operate on the entire initial sample")
        # Small matrices in double precision keep the rank order close to the
        # NumPy reference, including near-ties and rotations near 0 degrees.
        a, b = before[:, :3, :3].double(), after[:, :3, :3].double()
        best = (a*b).sum((1,2))
        for s in self.sym:
            best = torch.maximum(best, (a*(b @ s)).sum((1,2)))
        for left, right in self.axes:
            cosine = ((a @ left) * (b @ right)).sum(1)
            best = torch.maximum(best, 1 + 2 * cosine)
        angle = _degrees(best)
        order = torch.argsort(angle, descending=True, stable=True)
        if self.method == "delta_r" or self.options["strength"] == 0:
            keep = order[:self.k]
        else:
            keep = self._soft(order, angle, b, after[:, :3, 3].double()-before[:, :3, 3].double())
        self.kept_ids = self.initial_ids.index_select(0, keep)
        return keep

    def _soft(self, order, angle, rotation, translation):
        # Work in decreasing delta-R order. argmax then resolves ties consistently.
        values = angle.index_select(0, order)
        diff = values[:, None] - values[None, :]
        rank = (diff > 0).sum(1).double() + .5*((diff == 0).sum(1)-1)
        score = torch.round(rank/(len(order)-1) * 1e12) / 1e12
        rotation = rotation.index_select(0, order)
        flat = rotation.flatten(1)
        trace = flat @ flat.T
        for s in self.sym:
            alt = flat @ (rotation @ s).flatten(1).T
            trace = torch.maximum(trace, torch.maximum(alt,alt.T))
        for left, right in self.axes:
            alt = 1 + 2 * ((rotation @ left) @ (rotation @ right).T)
            trace = torch.maximum(trace, torch.maximum(alt, alt.T))
        t = translation.index_select(0,order)/self.diameter
        dt2 = (t[:,None,:]-t[None,:,:]).square().sum(-1)
        opt = self.options
        distance2 = (_degrees(trace)/opt["sigma_rotation_deg"]).square()
        distance2 += dt2 / opt["sigma_translation_ratio"]**2
        penalty = opt["strength"] * torch.exp(-.5*distance2)
        block = torch.zeros_like(score)
        selected = []
        for _ in range(self.k):
            # Keep the index on the GPU, without a scalar .item() synchronization.
            pick = (score-block).argmax().reshape(1)
            selected.append(pick)
            score.index_fill_(0, pick, -torch.inf)
            block = torch.maximum(block, penalty.index_select(0,pick).squeeze(0))
        return order.index_select(0,torch.cat(selected))
