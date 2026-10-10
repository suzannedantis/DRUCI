import torch.nn as nn

class PatchGANDiscriminator(nn.Module):
    """
    70x70 PatchGAN discriminator.
    Classifies overlapping 70x70 patches as real/fake.
    More stable than full-image discriminator.
    """
    def __init__(self, in_channels: int = 3, num_filters: int = 64):
        super().__init__()

        def block(in_f, out_f, normalize=True):
            layers = [nn.Conv2d(in_f, out_f, kernel_size=4, stride=2, padding=1, bias=not normalize)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels,        num_filters,   normalize=False),  # 128x128
            *block(num_filters,        num_filters*2),                    # 64x64
            *block(num_filters*2,      num_filters*4),                    # 32x32
            *block(num_filters*4,      num_filters*8, normalize=False),   # 31x31 (stride=1)
            nn.Conv2d(num_filters*8, 1, kernel_size=4, stride=1, padding=1)  # PatchGAN output
        )

    def forward(self, x):
        return self.model(x)