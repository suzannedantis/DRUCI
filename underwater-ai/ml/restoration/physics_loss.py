# ml/restoration/physics_loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class PhysicsLoss(nn.Module):
    """
    Physics-based loss using the Jaffe-McGlamery underwater image model:
    I(x) = J(x) * t(x) + B * (1 - t(x))
    
    Where: I = degraded image, J = scene radiance (restored),
           t = transmission map, B = background light
    
    Goal: Push generator to produce images that are physically consistent
    with underwater light propagation.
    """
    def __init__(self, lambda_dark: float = 0.5,
                 lambda_color: float = 1.0,
                 lambda_gradient: float = 0.5):
        super().__init__()
        self.lambda_dark = lambda_dark
        self.lambda_color = lambda_color
        self.lambda_gradient = lambda_gradient
    
    def dark_channel_loss(self, restored: torch.Tensor) -> torch.Tensor:
        """
        Restored images should have sparse dark channels (like natural images).
        Underwater images have elevated minimum channel values due to scattering.
        """
        # Min over color channels
        dark, _ = torch.min(restored, dim=1, keepdim=True)  # [B, 1, H, W]
        # We want the dark channel to be low (minimize it)
        return torch.mean(torch.abs(dark))
    
    def color_cast_loss(self, restored: torch.Tensor) -> torch.Tensor:
        """
        Underwater images have a strong blue-green color cast.
        Encourage channel balance in restored output.
        """
        # Mean value per channel
        r_mean = torch.mean(restored[:, 0, :, :])
        g_mean = torch.mean(restored[:, 1, :, :])
        b_mean = torch.mean(restored[:, 2, :, :])
        # Penalize deviation from equal channel means
        channel_mean = (r_mean + g_mean + b_mean) / 3
        return (torch.abs(r_mean - channel_mean) + 
                torch.abs(g_mean - channel_mean) + 
                torch.abs(b_mean - channel_mean))
    
    def gradient_loss(self, restored: torch.Tensor,
                      original: torch.Tensor) -> torch.Tensor:
        """Edge-preserving: restored image should preserve structural edges."""
        def sobel(x):
            dx = x[:, :, :, 1:] - x[:, :, :, :-1]
            dy = x[:, :, 1:, :] - x[:, :, :-1, :]
            return dx, dy
        
        orig_gray = torch.mean(original, dim=1, keepdim=True)
        rest_gray = torch.mean(restored, dim=1, keepdim=True)
        
        orig_dx, orig_dy = sobel(orig_gray)
        rest_dx, rest_dy = sobel(rest_gray)
        
        # Pad to match sizes
        loss_x = F.mse_loss(rest_dx, orig_dx)
        loss_y = F.mse_loss(rest_dy, orig_dy)
        return loss_x + loss_y
    
    def forward(self, restored: torch.Tensor,
                original: torch.Tensor) -> torch.Tensor:
        l_dark = self.dark_channel_loss(restored)
        l_color = self.color_cast_loss(restored)
        l_grad = self.gradient_loss(restored, original)
        
        total = (self.lambda_dark * l_dark + 
                 self.lambda_color * l_color + 
                 self.lambda_gradient * l_grad)
        return total, {"dark": l_dark.item(), 
                        "color": l_color.item(), 
                        "gradient": l_grad.item()}