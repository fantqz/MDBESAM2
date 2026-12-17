import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F


class APGM(nn.Module):
    tau_0 = 0.5
    kappa = 0.5
    A_min = 10
    k = (3, 3, 3)
    delta = 3

    @staticmethod
    def encode(prior, coords, labels):
        points = None
        if coords:
            points = {
                "point_coords": prior.new_tensor([coords], dtype=torch.float32),
                "point_labels": prior.new_tensor([labels], dtype=torch.int32),
            }
        dense = F.interpolate(
            prior, scale_factor=0.25, mode="bilinear", align_corners=False
        )
        return points, dense

    @torch.no_grad()
    def geometry(self, probabilities):
        assert probabilities.ndim == 4 and probabilities.size(1) == 1
        scores = probabilities.float().cpu().numpy()[:, 0]
        tau = np.maximum(
            self.tau_0,
            scores.mean((1, 2), keepdims=True)
            + self.kappa * scores.std((1, 2), keepdims=True),
        )
        active = scores > tau
        padded = np.pad(active, 2, mode="edge")
        closed = ndimage.binary_closing(padded, structure=np.ones(self.k, bool))[
            2:-2, 2:-2, 2:-2
        ]
        prompts = {}
        for z, (plane, score) in enumerate(zip(closed, scores)):
            ids, count = ndimage.label(plane, structure=np.ones((3, 3)))
            border = set(np.r_[ids[0], ids[-1], ids[:, 0], ids[:, -1]])
            mask = np.zeros_like(plane)
            coords = []
            h, w = plane.shape
            for k, region in enumerate(ndimage.find_objects(ids, count), 1):
                if k in border:
                    continue
                ys, xs = region
                inside = ids[region] == k
                if inside.sum() < self.A_min:
                    continue
                mask[region] |= inside
                peak = np.where(inside, score[region], -np.inf).argmax()
                y, x = np.unravel_index(peak, inside.shape)
                coords.extend(
                    [
                        (max(0, xs.start - self.delta), max(0, ys.start - self.delta)),
                        (
                            min(w - 1, xs.stop - 1 + self.delta),
                            min(h - 1, ys.stop - 1 + self.delta),
                        ),
                        (xs.start + x, ys.start + y),
                    ]
                )
            if coords:
                prompts[z] = mask, coords
        return prompts

    def forward(self, logits):
        S_t = logits.sigmoid()
        prompts = {}
        for z, (mask, coords) in self.geometry(S_t).items():
            prior = torch.as_tensor(mask, device=logits.device, dtype=torch.float32)[
                None, None
            ]
            prompts[z] = self.encode(prior, coords, [2, 3, 1] * (len(coords) // 3))
        return prompts

    def interactive(self, prediction, points=(), box=None):
        prior = prediction.clone()
        h, w = prior.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(h, device=prior.device),
            torch.arange(w, device=prior.device),
            indexing="ij",
        )
        coords, labels = [], []
        if box is not None:
            left, top, right, bottom = box
            if not (0 <= left < right < w and 0 <= top < bottom < h):
                raise ValueError("Invalid box bounds")
            inside = (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
            prior = torch.maximum(prior, inside.to(prior.dtype))
            coords.extend(
                [(left, top), (right, bottom), ((left + right) / 2, (top + bottom) / 2)]
            )
            labels.extend([2, 3, 1])
        for u, v, label in points:
            if not (0 <= u < w and 0 <= v < h and label in (0, 1)):
                raise ValueError("Invalid point")
            coords.append((u, v))
            labels.append(label)
            influence = torch.exp(-((x - u).square() + (y - v).square()) / 18.0)
            prior = torch.lerp(
                prior, prior.new_tensor(float(label)), influence.to(prior.dtype)
            )
        if not coords:
            raise ValueError("Supply a point or box")
        return self.encode(prior, coords, labels)
