"""Train the frame VAE on the prepared frames. CPU only, fully offline.

The split is by clip, not by frame: frames from the held-out clips are never
seen in training, so the reported validation number measures reconstruction
of genuinely unseen footage. An untrained model with the same seed is scored
on the same held-out frames first, so the training gain is a measured
difference, not an assumption.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from model import FrameVAE, vae_loss


def load_frames(index_path):
    """Return {clip_id: uint8 array (N, H, W, 3)} for every kept clip."""
    index = json.loads(Path(index_path).read_text())
    per_clip = {}
    for clip in index["clips"]:
        if not clip["kept"]:
            continue
        frames = sorted(Path(clip["frames_dir"]).glob("frame_*.png"))
        if not frames:
            continue
        arr = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in frames])
        per_clip[clip["clip_id"]] = arr
    return per_clip


def to_tensor(arr):
    return torch.from_numpy(arr).float().div(255.0).permute(0, 3, 1, 2)


@torch.no_grad()
def reconstruction_mse(model, x, batch=64):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(x), batch):
        chunk = x[i:i + batch]
        recon, _, _ = model(chunk)
        total += torch.sum((recon - chunk) ** 2).item()
        count += chunk.numel()
    return total / max(count, 1)


def train(data_dir="data", out_dir="checkpoints", epochs=25, batch_size=32,
          lr=1e-3, seed=1234, val_clip_positions=(1, 3), threads=2):
    # Cap intraop threads: on shared vCPU hosts, one thread per available
    # core beats oversubscription, which burns the run in synchronization.
    torch.set_num_threads(threads)
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_clip = load_frames(data_dir / "dataset_index.json")
    clip_ids = sorted(per_clip)
    val_ids = [clip_ids[p] for p in val_clip_positions if p < len(clip_ids)]
    train_ids = [c for c in clip_ids if c not in val_ids]
    x_train = to_tensor(np.concatenate([per_clip[c] for c in train_ids]))
    x_val = to_tensor(np.concatenate([per_clip[c] for c in val_ids]))

    torch.manual_seed(seed)
    baseline_model = FrameVAE(config.FRAME_SIZE, config.LATENT_DIM)
    val_mse_untrained = reconstruction_mse(baseline_model, x_val)
    del baseline_model

    torch.manual_seed(seed)
    model = FrameVAE(config.FRAME_SIZE, config.LATENT_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(x_train)
    epoch_losses = []
    start = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        running = 0.0
        for i in range(0, n, batch_size):
            chunk = x_train[perm[i:i + batch_size]]
            recon, mu, logvar = model(chunk)
            loss, _, _ = vae_loss(recon, chunk, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(chunk)
        epoch_losses.append(running / n)
        print(f"epoch {epoch + 1}/{epochs} loss {epoch_losses[-1]:.5f}",
              flush=True)
    seconds = time.time() - start
    val_mse_trained = reconstruction_mse(model, x_val)

    metrics = {
        "frames_train": int(n),
        "frames_val": int(len(x_val)),
        "train_clips": train_ids,
        "val_clips": val_ids,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_loss_first_epoch": epoch_losses[0],
        "train_loss_last_epoch": epoch_losses[-1],
        "val_recon_mse_untrained": val_mse_untrained,
        "val_recon_mse_trained": val_mse_trained,
        "train_seconds": round(seconds, 1),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    ckpt = {"state_dict": model.state_dict(),
            "img_size": config.FRAME_SIZE,
            "latent_dim": config.LATENT_DIM,
            "metrics": metrics}
    torch.save(ckpt, out_dir / "frame_vae.pt")
    (out_dir / "train_log.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Train the frame VAE (CPU, offline).")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    metrics = train(args.data, args.out, args.epochs, args.batch_size, args.lr)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
