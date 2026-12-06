"""Offline generation: latent traversals of the trained frame VAE, rendered
to MP4 with ffmpeg. No network access is used or needed at any point.

Modes:
- interp: encode two real frames and decode the latent path between them.
  Every intermediate frame is new: it appears in no source video.
- walk: encode one seed frame and decode a smooth random latent trajectory
  starting from it.
- prompt: pick a seed frame by keyword match against the dataset index
  (clip tags and file names), then run a walk from it. This is keyword
  seeded retrieval, not text conditioned generation; the README says so.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from model import FrameVAE


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = FrameVAE(ckpt["img_size"], ckpt["latent_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_frame_tensor(path, size):
    img = Image.open(path).convert("RGB").resize((size, size))
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def interp_frames(model, img_a, img_b, steps):
    mu_a, _ = model.encode(img_a)
    mu_b, _ = model.encode(img_b)
    frames = []
    for i in range(steps):
        t = i / max(steps - 1, 1)
        z = mu_a * (1 - t) + mu_b * t
        frames.append(model.decode(z)[0])
    return frames


@torch.no_grad()
def walk_frames(model, img, steps, scale=0.5, seed=0):
    """Decode a smooth random latent trajectory starting at the seed frame.

    scale is the total trajectory length as a fraction of the seed latent's
    own norm, so the walk distance adapts to the model instead of being an
    absolute number that means different things for different seeds.
    """
    mu, _ = model.encode(img)
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(steps, mu.shape[1], generator=gen)
    # Smooth the noise over time (depthwise, one filter per latent channel)
    # so the trajectory moves like video, not static.
    latent = noise.shape[1]
    kernel = torch.ones(latent, 1, 5) / 5.0
    smooth = torch.nn.functional.conv1d(
        noise.T.unsqueeze(0), kernel, padding=2, groups=latent)[0].T
    smooth = smooth / (smooth.norm(dim=1, keepdim=True) + 1e-8)
    ramp = torch.linspace(0.0, 1.0, steps).unsqueeze(1)
    distance = scale * float(mu.norm())
    frames = []
    for i in range(steps):
        z = mu + distance * ramp[i] * smooth[i]
        frames.append(model.decode(z)[0])
    return frames


def assemble_video(frames, out_path, fps=config.OUTPUT_FPS,
                   out_size=config.DISPLAY_SIZE):
    """Write frame tensors to an MP4 via ffmpeg. Returns the output path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            arr = (frame.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(Path(tmp) / f"frame_{i:04d}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-framerate", str(fps),
             "-i", str(Path(tmp) / "frame_%04d.png"),
             "-vf", f"scale={out_size}:{out_size}:flags=lanczos",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
             str(out_path)],
            check=True)
    return out_path


def probe_video(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
         "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    stream = info["streams"][0]
    num, den = stream["avg_frame_rate"].split("/")
    return {"width": stream["width"], "height": stream["height"],
            "fps": round(float(num) / float(den), 3),
            "frames": int(stream["nb_frames"]),
            "duration_s": round(float(info["format"]["duration"]), 3)}


def _hamming_hex(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def pick_default_pair(index_path):
    """Two seed frames from the pair of kept clips that look most different.

    Uses the sample hashes stored by data prep; returns (frame_a, frame_b)
    using each clip's middle frame.
    """
    index = json.loads(Path(index_path).read_text())
    kept = [c for c in index["clips"] if c["kept"] and c["frame_count"] > 0]
    best, best_dist = None, -1
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            dist = sum(_hamming_hex(a, b) for a, b in zip(
                kept[i]["sample_hashes"], kept[j]["sample_hashes"]))
            if dist > best_dist:
                best, best_dist = (kept[i], kept[j]), dist
    def middle_frame(clip):
        frames = sorted(Path(clip["frames_dir"]).glob("frame_*.png"))
        return frames[len(frames) // 2]
    return middle_frame(best[0]), middle_frame(best[1])


def prompt_seed_frame(prompt, index_path):
    """Keyword match a prompt against clip tags and names. Returns a frame."""
    index = json.loads(Path(index_path).read_text())
    words = set(prompt.lower().split())
    best, best_score = None, 0
    for clip in index["clips"]:
        if not clip["kept"] or clip["frame_count"] == 0:
            continue
        haystack = set(clip["tags"]) | set(clip["source_name"].lower().split("-"))
        score = len(words & haystack)
        if score > best_score:
            best, best_score = clip, score
    if best is None:
        raise ValueError(f"no clip matches prompt keywords: {prompt!r}")
    frames = sorted(Path(best["frames_dir"]).glob("frame_*.png"))
    return frames[len(frames) // 2]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Generate video offline from the trained model.")
    ap.add_argument("--checkpoint", default="checkpoints/frame_vae.pt")
    ap.add_argument("--mode", choices=["interp", "walk", "prompt"], default="interp")
    ap.add_argument("--index", default="data/dataset_index.json")
    ap.add_argument("--image-a", default=None)
    ap.add_argument("--image-b", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--steps", type=int, default=config.DEFAULT_STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/sample.mp4")
    args = ap.parse_args()

    model, ckpt = load_model(args.checkpoint)
    size = ckpt["img_size"]
    if args.mode == "interp":
        if args.image_a and args.image_b:
            fa, fb = Path(args.image_a), Path(args.image_b)
        else:
            fa, fb = pick_default_pair(args.index)
        frames = interp_frames(model, load_frame_tensor(fa, size),
                               load_frame_tensor(fb, size), args.steps)
    elif args.mode == "walk":
        seed_frame = Path(args.image_a) if args.image_a else pick_default_pair(args.index)[0]
        frames = walk_frames(model, load_frame_tensor(seed_frame, size),
                             args.steps, seed=args.seed)
    else:
        seed_frame = prompt_seed_frame(args.prompt or "", args.index)
        frames = walk_frames(model, load_frame_tensor(seed_frame, size),
                             args.steps, seed=args.seed)
    out = assemble_video(frames, args.out)
    print(json.dumps({"output": str(out), **probe_video(out)}, indent=2))


if __name__ == "__main__":
    main()
