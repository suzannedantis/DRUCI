# ml/restoration/cyclegan/generator.py
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels)
        )
    def forward(self, x):
        return x + self.block(x)  # Skip connection

class Generator(nn.Module):
    def __init__(self, in_channels: int = 3, num_residuals: int = 9):
        super().__init__()
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]

        # Downsampling: 64 → 128 → 256
        in_f = 64
        for _ in range(2):
            out_f = in_f * 2
            model += [
                nn.Conv2d(in_f, out_f, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True)
            ]
            in_f = out_f   # in_f = 256 after this loop

        # Residual blocks at 256 channels
        for _ in range(num_residuals):
            model += [ResidualBlock(in_f)]

        # Upsampling: 256 → 128 → 64
        for _ in range(2):
            out_f = in_f // 2
            model += [
                nn.ConvTranspose2d(in_f, out_f, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True)
            ]
            in_f = out_f   # in_f = 64 after this loop

        # Output
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, in_channels, 7),
            nn.Tanh()
        ]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)
    
    def forward(self, x):
        return self.model(x)