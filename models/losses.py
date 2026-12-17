import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F


class EdgeDTLoss(nn.Module):
    mu = 1.0
    eps_W = 1e-6

    def __init__(self):
        super().__init__()
        horizontal = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        )
        diagonal = torch.tensor([[-2.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
        kernels = torch.stack([horizontal, horizontal.T, diagonal, diagonal.flip(1)])
        self.register_buffer("sobel", kernels[:, None])

    def edges(self, x):
        return F.conv2d(x, self.sobel, padding=1).abs().amax(1, keepdim=True)

    @torch.no_grad()
    def weights(self, reference):
        contours = reference[:, 0].gt(0).cpu().numpy()
        weights = np.stack(
            [
                (
                    np.exp(-self.mu * ndimage.distance_transform_edt(~edge))
                    + self.eps_W
                    if edge.any()
                    else np.full(edge.shape, self.eps_W)
                )
                for edge in contours
            ]
        )
        return reference.new_tensor(weights)[:, None]

    def forward(self, probability, target):
        reference = self.edges(target)
        residual = (self.edges(probability) - reference).square()
        return (self.weights(reference) * residual).mean()


class MDBELoss(nn.Module):
    lambda_dice = lambda_focal = lambda_edge = 1.0
    eps_D = 1e-6
    alpha = 0.75
    gamma = 2.0

    def __init__(self):
        super().__init__()
        self.edge = EdgeDTLoss()

    def forward(self, logits, target):
        logits = logits.float()
        target = target.to(logits)
        probability = logits.sigmoid()
        overlap = (probability * target).mean((-2, -1))
        total = (probability + target).mean((-2, -1))
        dice = 1 - ((2 * overlap + self.eps_D) / (total + self.eps_D)).mean()
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        alpha = self.alpha * target + (1 - self.alpha) * (1 - target)
        pt = torch.where(target.bool(), probability, 1 - probability)
        focal = (alpha * (1 - pt).pow(self.gamma) * ce).mean()
        return (
            self.lambda_dice * dice
            + self.lambda_focal * focal
            + self.lambda_edge * self.edge(probability, target)
        )
