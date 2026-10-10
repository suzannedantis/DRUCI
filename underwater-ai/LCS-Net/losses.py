"""
Loss functions for Option B training.

L_total = w_mse * L_mse + w_ssim * L_ssim + w_perc * L_perceptual
          + w_anchor * L_color_anchor

No adversarial or cycle-consistency term -- there's no discriminator in
this architecture by design (see model.py docstring).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# --------------------------------------------------------------------------
# SSIM (implemented directly, no extra dependency)
# --------------------------------------------------------------------------

def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window_2d = g.T @ g
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11,
         sigma: float = 1.5, data_range: float = 1.0) -> torch.Tensor:
    """Returns mean SSIM over the batch (scalar tensor)."""
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma, channels, img1.device, img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


class SSIMLoss(nn.Module):
    def forward(self, pred, target):
        return 1.0 - ssim(pred, target)


# --------------------------------------------------------------------------
# VGG perceptual loss
# --------------------------------------------------------------------------

class VGGPerceptualLoss(nn.Module):
    """L2 distance between VGG19 features at a mid-level layer (relu3_4 by
    default). Weights are frozen; only used to compute the loss."""

    _IMAGENET_MEAN = [0.485, 0.456, 0.406]
    _IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, layer_index: int = 18, pretrained: bool = True):
        # layer_index=18 corresponds to relu3_4 in torchvision's vgg19.features
        super().__init__()
        try:
            weights = torchvision.models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
            vgg = torchvision.models.vgg19(weights=weights)
        except Exception:
            vgg = torchvision.models.vgg19(pretrained=pretrained)
        self.features = vgg.features[:layer_index].eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1))

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        pred_feat = self.features(self._normalize(pred))
        with torch.no_grad():
            target_feat = self.features(self._normalize(target))
        return F.mse_loss(pred_feat, target_feat)


# --------------------------------------------------------------------------
# Color-anchor loss (the diagnostic-safety term)
# --------------------------------------------------------------------------

class ColorAnchorLoss(nn.Module):
    """Penalizes the fused output's local-patch color means for drifting
    from the physics branch's color means. This is the term that keeps the
    learned detail branch from being able to repaint diagnostic color
    (e.g. inventing or erasing a bleached/diseased look) -- it can sharpen
    detail, but its color has to stay close to what the physically-grounded
    DCP branch says, patch by patch."""

    def __init__(self, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, j_fused: torch.Tensor, j_phys: torch.Tensor):
        p = self.patch_size
        fused_means = F.avg_pool2d(j_fused, kernel_size=p, stride=p)
        phys_means = F.avg_pool2d(j_phys, kernel_size=p, stride=p)
        return F.l1_loss(fused_means, phys_means)


# --------------------------------------------------------------------------
# Combined loss
# --------------------------------------------------------------------------

class CombinedLoss(nn.Module):
    def __init__(self, w_mse: float = 1.0, w_ssim: float = 0.7, w_perceptual: float = 0.1,
                 w_anchor: float = 0.4, use_perceptual: bool = True):
        super().__init__()
        self.w_mse = w_mse
        self.w_ssim = w_ssim
        self.w_perceptual = w_perceptual
        self.w_anchor = w_anchor

        self.mse = nn.MSELoss()
        self.ssim_loss = SSIMLoss()
        self.color_anchor = ColorAnchorLoss()
        self.use_perceptual = use_perceptual
        if use_perceptual:
            self.perceptual = VGGPerceptualLoss()

    def forward(self, j_fused: torch.Tensor, j_phys: torch.Tensor, gt: torch.Tensor = None):
        """
        j_fused: model output, (B,3,H,W) in [0,1]
        j_phys:  DCP output, (B,3,H,W) in [0,1] -- used for the color-anchor term
        gt:      ground-truth reference, (B,3,H,W) in [0,1], or None for
                 unpaired/no-reference batches (in which case only the
                 color-anchor term is applied -- see note below).
        """
        losses = {}
        total = 0.0

        if gt is not None:
            l_mse = self.mse(j_fused, gt)
            l_ssim = self.ssim_loss(j_fused, gt)
            losses["mse"] = l_mse
            losses["ssim"] = l_ssim
            total = total + self.w_mse * l_mse + self.w_ssim * l_ssim

            if self.use_perceptual:
                l_perc = self.perceptual(j_fused, gt)
                losses["perceptual"] = l_perc
                total = total + self.w_perceptual * l_perc

        # Color-anchor applies regardless of whether a paired GT exists --
        # it only needs the physics branch's output, so it's also your
        # safety net when fine-tuning on unpaired, newly-collected images
        # that don't have a reference yet.
        l_anchor = self.color_anchor(j_fused, j_phys)
        losses["color_anchor"] = l_anchor
        total = total + self.w_anchor * l_anchor

        losses["total"] = total
        return total, losses


if __name__ == "__main__":
    torch.manual_seed(0)
    loss_fn = CombinedLoss(use_perceptual=False)  # skip VGG download in smoke test
    pred = torch.rand(2, 3, 64, 64)
    phys = torch.rand(2, 3, 64, 64)
    gt = torch.rand(2, 3, 64, 64)
    total, parts = loss_fn(pred, phys, gt)
    print("losses.py smoke test passed:", {k: round(v.item(), 4) for k, v in parts.items()})
