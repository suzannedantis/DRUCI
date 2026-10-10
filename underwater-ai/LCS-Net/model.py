"""
Model definitions for Option B: physics branch (DCP, non-learned, see dcp.py)
+ a lightweight learned detail/color branch (LCSNetLite, an LCS-Net-style
network: Learnable Color Correction Module + depthwise-first inverted
residual blocks + a selective multi-scale dilated bottleneck) + a small
learned gating network that fuses the two per-pixel.

Everything here is a plain supervised CNN -- no discriminator, no
adversarial loss, no GAN training instability. That's deliberate: it keeps
training stable/reproducible and keeps the model from having any incentive
to hallucinate detail it wasn't shown, which matters when the restored
color is itself the diagnostic signal (coral bleaching / disease color).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

class LCCM(nn.Module):
    """Learnable Color Correction Module.

    Predicts an image-adaptive global affine color transform (a 3x3 matrix
    + per-channel bias) from global color statistics, and applies it
    uniformly to every pixel. Cheap (global pooling + two 1x1 convs) and
    interpretable: you can log the predicted 3x3 matrix per image as a
    sanity check that the network isn't doing anything exotic to the color.
    """

    def __init__(self, in_channels: int = 3, hidden: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.predictor = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            # 12 outputs = 3x3 matrix (9) + 3 bias terms
            nn.Conv2d(hidden, 12, kernel_size=1),
        )
        # Initialize near-identity so training starts from "no correction".
        nn.init.zeros_(self.predictor[-1].weight)
        with torch.no_grad():
            bias = self.predictor[-1].bias
            bias.zero_()
            identity = torch.tensor([1., 0., 0., 0., 1., 0., 0., 0., 1.])
            bias[:9] = identity

    def forward(self, x: torch.Tensor):
        """x: (B, 3, H, W) in [0, 1]. Returns (color-corrected x, 3x3 matrix, bias)."""
        b, c, h, w = x.shape
        pooled = self.pool(x)  # (B, 3, 1, 1)
        params = self.predictor(pooled).view(b, 12)
        matrix = params[:, :9].view(b, 3, 3)
        bias = params[:, 9:].view(b, 3, 1, 1)

        # Apply per-pixel 3x3 color transform: out_c = sum_c' M[c,c'] * x_c' + bias_c
        x_flat = x.view(b, 3, h * w)
        out = torch.bmm(matrix, x_flat).view(b, 3, h, w) + bias
        return out, matrix, bias


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class DFIRB(nn.Module):
    """Depthwise-First Inverted Residual Block.

    7x7 depthwise conv (large effective receptive field, cheap because it's
    depthwise) -> 1x1 expand (ratio r) + GELU -> 1x1 project -> SE -> residual.
    """

    def __init__(self, channels: int, expand_ratio: int = 2, kernel_size: int = 7):
        super().__init__()
        hidden = channels * expand_ratio
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=kernel_size,
                                 padding=kernel_size // 2, groups=channels)
        self.norm = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.project = nn.Conv2d(hidden, channels, kernel_size=1)
        self.se = SqueezeExcite(channels)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.act(x)
        x = self.project(x)
        x = self.se(x)
        return x + residual


class SMSDB(nn.Module):
    """Selective Multi-Scale Dilated Block (bottleneck).

    Four parallel branches (plain 3x3, dilated 3x3 @ rate 2, dilated 3x3 @
    rate 4, global-context) capture local texture, mid-range and long-range
    scattering patterns, and scene-level color/illumination cues
    respectively. Outputs are concatenated, fused with a 1x1 conv, and
    selectively channel-reweighted (SE-style) so the network can lean on
    whichever scale is most informative for a given water condition.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        branch_ch = max(channels // reduction, 8)
        self.branch_local = nn.Conv2d(channels, branch_ch, kernel_size=3, padding=1)
        self.branch_mid = nn.Conv2d(channels, branch_ch, kernel_size=3, padding=2, dilation=2)
        self.branch_long = nn.Conv2d(channels, branch_ch, kernel_size=3, padding=4, dilation=4)
        self.branch_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, branch_ch, kernel_size=1),
        )
        self.fuse = nn.Conv2d(branch_ch * 4, channels, kernel_size=1)
        self.reweight = SqueezeExcite(channels)
        self.act = nn.GELU()

    def forward(self, x):
        h, w = x.shape[-2:]
        b_local = self.branch_local(x)
        b_mid = self.branch_mid(x)
        b_long = self.branch_long(x)
        b_global = self.branch_global(x)
        b_global = F.interpolate(b_global, size=(h, w), mode="nearest")

        fused = torch.cat([b_local, b_mid, b_long, b_global], dim=1)
        fused = self.act(self.fuse(fused))
        fused = self.reweight(fused)
        return fused + x


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class UpBlock(nn.Module):
    """PixelShuffle-based upsampling + skip concatenation + one DF-IRB refine."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.pre = nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(2)
        self.merge = nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=1)
        self.refine = DFIRB(out_ch)

    def forward(self, x, skip):
        x = self.shuffle(self.pre(x))
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.merge(x)
        x = self.refine(x)
        return x


# --------------------------------------------------------------------------
# Detail / color branch (LCSNetLite)
# --------------------------------------------------------------------------

class LCSNetLite(nn.Module):
    """Lightweight LCS-Net-style restoration network.

    LCCM (global color correction) -> stem -> 2-level encoder of DF-IRB
    blocks -> SMSDB bottleneck -> 2-level PixelShuffle decoder with skip
    connections -> residual prediction head added back to the
    color-corrected input.

    Default channel widths (24 / 48 / 96) keep this in the "lightweight"
    tier (a few hundred K to ~1-2M parameters depending on blocks_per_stage)
    -- see count_parameters() at the bottom of this file.
    """

    def __init__(self, base_ch: int = 24, blocks_per_stage: int = 2):
        super().__init__()
        self.lccm = LCCM()

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.stem = nn.Conv2d(3, c1, kernel_size=3, padding=1)
        self.enc1 = nn.Sequential(*[DFIRB(c1) for _ in range(blocks_per_stage)])

        self.down1 = DownBlock(c1, c2)
        self.enc2 = nn.Sequential(*[DFIRB(c2) for _ in range(blocks_per_stage)])

        self.down2 = DownBlock(c2, c3)
        self.bottleneck = SMSDB(c3)

        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)

        self.head = nn.Conv2d(c1, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)  # start as identity (output = color-corrected input)

    def forward(self, x: torch.Tensor):
        color_corrected, matrix, bias = self.lccm(x)

        s0 = self.stem(color_corrected)
        s1 = self.enc1(s0)
        s2 = self.enc2(self.down1(s1))
        s3 = self.bottleneck(self.down2(s2))

        d2 = self.up2(s3, s2)
        d1 = self.up1(d2, s1)

        residual = self.head(d1)
        out = torch.clamp(color_corrected + residual, 0.0, 1.0)
        return out, {"matrix": matrix, "bias": bias, "color_corrected": color_corrected}


# --------------------------------------------------------------------------
# Gating / fusion network
# --------------------------------------------------------------------------

def sobel_edge_density(x: torch.Tensor) -> torch.Tensor:
    """Non-learned Sobel edge-magnitude map, used as a gating input so the
    fusion network can lean toward the detail branch where there's texture
    and toward the physics branch in flat/hazy regions. x: (B,3,H,W) -> (B,1,H,W)."""
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    # normalize per-image to [0,1] for scale stability across images
    b = mag.shape[0]
    flat = mag.view(b, -1)
    mn = flat.min(dim=1, keepdim=True).values.view(b, 1, 1, 1)
    mx = flat.max(dim=1, keepdim=True).values.view(b, 1, 1, 1)
    return (mag - mn) / (mx - mn + 1e-6)


class GatingNetwork(nn.Module):
    """Predicts a per-pixel alpha map in [0,1] used as:
        J_fused = alpha * J_phys + (1 - alpha) * J_cnn
    Inputs: J_phys (3), J_cnn (3), haze indicator 1-t (1), edge density (1) = 8 channels.
    Small on purpose -- this is meant to add negligible compute."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, j_phys, j_cnn, haze_indicator, edge_density):
        gate_input = torch.cat([j_phys, j_cnn, haze_indicator, edge_density], dim=1)
        alpha = self.net(gate_input)  # (B,1,H,W)
        return alpha


class FusionModel(nn.Module):
    """Full Option-B model: physics branch is precomputed outside this
    module (see dataset.py, which runs dcp.dehaze() as a preprocessing
    step) and passed in as `j_phys` / `t_map`. This module owns only the
    learned parts: the detail/color branch and the gating network.
    """

    def __init__(self, base_ch: int = 24, blocks_per_stage: int = 2):
        super().__init__()
        self.detail_branch = LCSNetLite(base_ch=base_ch, blocks_per_stage=blocks_per_stage)
        self.gate = GatingNetwork()

    def forward(self, x_raw: torch.Tensor, j_phys: torch.Tensor, t_map: torch.Tensor):
        """
        x_raw:  (B,3,H,W) raw (or WB+CLAHE-preprocessed) input image, [0,1]
        j_phys: (B,3,H,W) DCP-dehazed output, precomputed, [0,1]
        t_map:  (B,1,H,W) DCP transmission map, precomputed, [0,1]
        """
        j_cnn, lccm_info = self.detail_branch(x_raw)

        haze_indicator = 1.0 - t_map
        edge_density = sobel_edge_density(x_raw).detach()  # non-learned, no grad needed

        alpha = self.gate(j_phys, j_cnn, haze_indicator, edge_density)
        j_fused = alpha * j_phys + (1.0 - alpha) * j_cnn
        j_fused = torch.clamp(j_fused, 0.0, 1.0)

        return j_fused, {"j_cnn": j_cnn, "alpha": alpha, **lccm_info}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = FusionModel(base_ch=24, blocks_per_stage=2)
    x = torch.rand(2, 3, 128, 128)
    j_phys = torch.rand(2, 3, 128, 128)
    t_map = torch.rand(2, 1, 128, 128)

    out, info = model(x, j_phys, t_map)
    assert out.shape == (2, 3, 128, 128)
    assert info["alpha"].shape == (2, 1, 128, 128)
    assert out.min() >= 0.0 and out.max() <= 1.0

    n_detail = count_parameters(model.detail_branch)
    n_gate = count_parameters(model.gate)
    print(f"model.py smoke test passed. output shape={tuple(out.shape)}")
    print(f"detail branch params: {n_detail:,}")
    print(f"gating network params: {n_gate:,}")
    print(f"total learned params: {n_detail + n_gate:,}")
