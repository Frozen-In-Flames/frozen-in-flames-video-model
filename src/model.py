"""A small convolutional variational autoencoder over single frames.

The phase one model learns the visual distribution of frames from Aries's
own clips. Video is produced by traversing the learned latent space over
time and decoding each step to a frame (see generate.py). The network is
small enough to train on CPU in minutes and has no pretrained weights of
any kind: every parameter is learned from the owner's data only.
"""

import torch
from torch import nn


class FrameVAE(nn.Module):
    def __init__(self, img_size=64, latent_dim=128):
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError("img_size must be divisible by 16")
        self.img_size = img_size
        self.latent_dim = latent_dim
        self.bottleneck = img_size // 16  # spatial edge after 4 stride-2 convs

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        flat = 128 * self.bottleneck * self.bottleneck
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_dec(z).view(-1, 128, self.bottleneck, self.bottleneck)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=0.001):
    """Reconstruction MSE plus a lightly weighted KL term.

    A small beta keeps reconstructions sharp at this scale while still
    regularizing the latent space enough for smooth traversal.
    """
    recon_loss = nn.functional.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss, kl
