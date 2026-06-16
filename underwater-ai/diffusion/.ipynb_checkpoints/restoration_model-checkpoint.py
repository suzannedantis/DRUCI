import torch
import torch.nn as nn
import torch.nn.functional as F
class PhysicsGuidedAttentionUNet(nn.Module):
    """
    Attention U-Net for underwater image restoration.
    Physics branch: learns per-image transmission + atmospheric light estimates
    that regularise the main enhancement path.
    """
    def __init__(self, in_ch=3, out_ch=3, base_ch=64):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_ch,       base_ch)       # 256
        self.enc2 = Down(base_ch,     base_ch * 2)          # 128
        self.enc3 = Down(base_ch * 2, base_ch * 4)          # 64
        self.enc4 = Down(base_ch * 4, base_ch * 8)          # 32
        # Bottleneck
        self.bottleneck = Down(base_ch * 8, base_ch * 16)   # 16
        # Physics estimation branch (small MLP on bottleneck features)
        self.physics_pool = nn.AdaptiveAvgPool2d(1)
        self.physics_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 16, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 7),     # [A_r, A_g, A_b, t_mean, red_att, green_att, backscatter]
            nn.Sigmoid()
        )
        # Decoder
        self.dec4 = Up(base_ch * 16, base_ch * 8, base_ch * 8)
        self.dec3 = Up(base_ch * 8,  base_ch * 4, base_ch * 4)
        self.dec2 = Up(base_ch * 4,  base_ch * 2, base_ch * 2)
        self.dec1 = Up(base_ch * 2,  base_ch,     base_ch)
        # Output
        self.output_conv = nn.Sequential(
            nn.Conv2d(base_ch, out_ch, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encode
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b  = self.bottleneck(e4)
        # Physics params from bottleneck
        physics_params = self.physics_head(self.physics_pool(b))
        # Decode
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        output = self.output_conv(d1)
        return output, physics_params

# ─── U-Net blocks ────────────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, use_cbam=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.cbam = CBAM(out_ch) if use_cbam else nn.Identity()

    def forward(self, x):
        return self.cbam(self.block(x))


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Pad if spatial dims mismatch (edge case)
        dy = skip.shape[2] - x.shape[2]
        dx = skip.shape[3] - x.shape[3]
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))

# ─── CBAM Attention Block ────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x))
        mx  = self.mlp(self.max_pool(x))
        return self.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial  = SpatialAttention()

    def forward(self, x):
        x = x * self.channel(x)
        x = x * self.spatial(x)
        return x