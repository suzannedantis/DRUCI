# ml/restoration/cyclegan/trainer.py
import pytorch_lightning as pl
import torch
import itertools
from .generator import Generator
from .discriminator import PatchGANDiscriminator
from ..physics_loss import PhysicsLoss

class CycleGANTrainer(pl.LightningModule):
    """
    Domains: A = hazy underwater, B = clear images
    G_AB: hazy → clear (our main restoration model)
    G_BA: clear → hazy (for cycle consistency)
    """
    def __init__(self, lr: float = 2e-4, lambda_cycle: float = 10.0,
                 lambda_identity: float = 0.5, lambda_physics: float = 1.0):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        
        # Generators
        self.G_AB = Generator()  # hazy → clear
        self.G_BA = Generator()  # clear → hazy
        
        # Discriminators
        self.D_A = PatchGANDiscriminator()
        self.D_B = PatchGANDiscriminator()
        
        # Loss functions
        self.gan_loss = torch.nn.MSELoss()   # LSGAN for training stability
        self.cycle_loss = torch.nn.L1Loss()
        self.identity_loss = torch.nn.L1Loss()
        self.physics_loss = PhysicsLoss()
    
    def training_step(self, batch, batch_idx):
        real_A, real_B = batch   # hazy, clear
        opt_G, opt_D_A, opt_D_B = self.optimizers()
        
        # ---- Train Generators ----
        opt_G.zero_grad()
        
        fake_B = self.G_AB(real_A)   # hazy → clear
        fake_A = self.G_BA(real_B)   # clear → hazy
        
        # Adversarial loss (fool discriminators)
        pred_fake_B = self.D_B(fake_B)
        pred_fake_A = self.D_A(fake_A)
        real_label = torch.ones_like(pred_fake_B)
        
        loss_G_AB = self.gan_loss(pred_fake_B, real_label)
        loss_G_BA = self.gan_loss(pred_fake_A, real_label)
        
        # Cycle consistency loss
        cyc_A = self.G_BA(fake_B)   # A → B → A
        cyc_B = self.G_AB(fake_A)   # B → A → B
        loss_cyc = (self.cycle_loss(cyc_A, real_A) + 
                    self.cycle_loss(cyc_B, real_B))
        
        # Identity loss (optional but stabilizes color)
        idt_A = self.G_AB(real_B)   # clear through clear→clear generator
        idt_B = self.G_BA(real_A)
        loss_idt = (self.identity_loss(idt_A, real_B) + 
                    self.identity_loss(idt_B, real_A))
        
        # Physics loss (our key contribution)
        phys_loss, phys_components = self.physics_loss(fake_B, real_A)
        
        # Total generator loss
        loss_G = (loss_G_AB + loss_G_BA + 
                  self.hparams.lambda_cycle * loss_cyc + 
                  self.hparams.lambda_identity * loss_idt + 
                  self.hparams.lambda_physics * phys_loss)
        
        self.manual_backward(loss_G)
        opt_G.step()
        
        # ---- Train Discriminators ----
        # D_B: real clear vs. fake clear
        opt_D_B.zero_grad()
        real_label = torch.ones_like(self.D_B(real_B))
        fake_label = torch.zeros_like(self.D_B(fake_B.detach()))
        loss_D_B = 0.5 * (self.gan_loss(self.D_B(real_B), real_label) + 
                           self.gan_loss(self.D_B(fake_B.detach()), fake_label))
        self.manual_backward(loss_D_B)
        opt_D_B.step()
        
        # Log all losses
        self.log_dict({
            "loss_G": loss_G, "loss_D_B": loss_D_B,
            "loss_cyc": loss_cyc, "loss_physics": phys_loss,
            **{f"phys_{k}": v for k, v in phys_components.items()}
        }, prog_bar=True)
    
    def configure_optimizers(self):
        opt_G = torch.optim.Adam(
            itertools.chain(self.G_AB.parameters(), self.G_BA.parameters()),
            lr=self.hparams.lr, betas=(0.5, 0.999)
        )
        opt_D_A = torch.optim.Adam(self.D_A.parameters(), 
                                    lr=self.hparams.lr, betas=(0.5, 0.999))
        opt_D_B = torch.optim.Adam(self.D_B.parameters(), 
                                    lr=self.hparams.lr, betas=(0.5, 0.999))
        
        # Learning rate decay after 100 epochs (classic CycleGAN schedule)
        scheduler_G = torch.optim.lr_scheduler.LinearLR(
            opt_G, start_factor=1.0, end_factor=0.0, total_iters=100
        )
        return [opt_G, opt_D_A, opt_D_B], [scheduler_G]

# --- LAUNCH TRAINING ---
# python -m ml.restoration.cyclegan.trainer (in Colab/Kaggle)
# trainer = pl.Trainer(max_epochs=200, accelerator='gpu', devices=1,
#                      log_every_n_steps=10, precision='16-mixed')
# trainer.fit(model, datamodule=UnderwaterDataModule())