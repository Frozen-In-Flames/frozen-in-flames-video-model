"""Tests for offline generation: interpolation, assembly, prompt seeding."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import generate
from model import FrameVAE


class TestGenerate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = FrameVAE(img_size=32, latent_dim=16)
        self.model.eval()

    def test_interp_frames_shape_and_range(self):
        a = torch.zeros(1, 3, 32, 32)
        b = torch.ones(1, 3, 32, 32)
        frames = generate.interp_frames(self.model, a, b, steps=6)
        self.assertEqual(len(frames), 6)
        for f in frames:
            self.assertEqual(f.shape, (3, 32, 32))
            self.assertTrue(bool((f >= 0).all()) and bool((f <= 1).all()))
        # Endpoints decode the two endpoint latents, so the sequence must move.
        self.assertFalse(torch.allclose(frames[0], frames[-1]))

    def test_walk_frames_deterministic_with_seed(self):
        img = torch.rand(1, 3, 32, 32)
        f1 = generate.walk_frames(self.model, img, steps=5, seed=42)
        f2 = generate.walk_frames(self.model, img, steps=5, seed=42)
        self.assertEqual(len(f1), 5)
        self.assertTrue(torch.allclose(f1[-1], f2[-1]))

    def test_assembled_video_probes_correctly(self):
        frames = [torch.rand(3, 32, 32) for _ in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            out = generate.assemble_video(frames, Path(tmp) / "t.mp4",
                                          fps=8, out_size=64)
            info = generate.probe_video(out)
            self.assertEqual(info["width"], 64)
            self.assertEqual(info["height"], 64)
            self.assertEqual(info["frames"], 6)
            self.assertAlmostEqual(info["fps"], 8.0, places=2)
            self.assertAlmostEqual(info["duration_s"], 0.75, delta=0.1)

    def test_prompt_seed_matches_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for clip_id, tags in [("clip_000", ["clip", "screen", "recording"]),
                                  ("clip_001", ["clip", "exported"])]:
                d = root / clip_id
                d.mkdir()
                Image.new("RGB", (32, 32), "red").save(d / "frame_0000.png")
            index = {"clips": [
                {"clip_id": "clip_000", "kept": True, "frame_count": 1,
                 "tags": ["clip", "screen", "recording"],
                 "source_name": "a-screenrecording.mp4", "frames_dir": str(root / "clip_000")},
                {"clip_id": "clip_001", "kept": True, "frame_count": 1,
                 "tags": ["clip", "exported"],
                 "source_name": "b-exported.mp4", "frames_dir": str(root / "clip_001")},
            ]}
            idx_path = root / "index.json"
            idx_path.write_text(json.dumps(index))
            frame = generate.prompt_seed_frame("screen recording please", idx_path)
            self.assertIn("clip_000", str(frame))
            with self.assertRaises(ValueError):
                generate.prompt_seed_frame("underwater basket weaving", idx_path)


if __name__ == "__main__":
    unittest.main()
