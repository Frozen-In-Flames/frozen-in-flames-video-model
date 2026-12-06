"""Tests for the frame VAE: shapes, learning, checkpoint round trip."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model import FrameVAE, vae_loss


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = FrameVAE(img_size=32, latent_dim=16)

    def test_forward_shapes(self):
        x = torch.rand(2, 3, 32, 32)
        recon, mu, logvar = self.model(x)
        self.assertEqual(recon.shape, x.shape)
        self.assertEqual(mu.shape, (2, 16))
        self.assertEqual(logvar.shape, (2, 16))
        self.assertTrue(bool((recon >= 0).all()) and bool((recon <= 1).all()))

    def test_training_reduces_loss_on_fixed_batch(self):
        # A smooth synthetic batch the model can actually fit.
        base = torch.linspace(0, 1, 32).view(1, 1, 32, 1)
        x = (base + torch.linspace(0, 1, 32).view(1, 1, 1, 32)) / 2
        x = x.repeat(8, 3, 1, 1).clamp(0, 1)
        opt = torch.optim.Adam(self.model.parameters(), lr=5e-3)
        losses = []
        for _ in range(60):
            recon, mu, logvar = self.model(x)
            loss, _, _ = vae_loss(recon, x, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0] * 0.7,
                        f"loss did not fall enough: {losses[0]:.4f} to {losses[-1]:.4f}")

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            torch.save({"state_dict": self.model.state_dict(),
                        "img_size": 32, "latent_dim": 16, "metrics": {}}, path)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            other = FrameVAE(ckpt["img_size"], ckpt["latent_dim"])
            other.load_state_dict(ckpt["state_dict"])
            other.eval()
            self.model.eval()
            z = torch.randn(3, 16)
            with torch.no_grad():
                self.assertTrue(torch.allclose(self.model.decode(z),
                                               other.decode(z)))


if __name__ == "__main__":
    unittest.main()
