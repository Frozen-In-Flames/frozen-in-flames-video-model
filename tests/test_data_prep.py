"""Tests for data prep: manifest parsing, dedupe, normalization, frames."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import data_prep

FIXTURES = Path(__file__).resolve().parent / "_tmp_fixtures"
REL = "~/workspace/video-model-app/tests/_tmp_fixtures"


def make_clip(path, pattern, seconds=2):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"{pattern}=duration={seconds}:size=160x120:rate=10",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True)


class TestDataPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(FIXTURES, ignore_errors=True)
        FIXTURES.mkdir(parents=True)
        make_clip(FIXTURES / "clip_a.mp4", "testsrc2")
        make_clip(FIXTURES / "clip_b.mp4", "smptebars")
        # Re-encode of clip_a: different bytes, same pictures.
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(FIXTURES / "clip_a.mp4"),
             "-c:v", "libx264", "-crf", "32", str(FIXTURES / "clip_a_re.mp4")],
            check=True)
        shutil.copy(FIXTURES / "clip_a.mp4", FIXTURES / "clip_a_copy.mp4")
        manifest = f"""# Test manifest

## Group A: personal (4 files)

| File | Path | Size (MB) | Duration (s) |
| --- | --- | --- | --- |
| clip_a.mp4 | {REL}/clip_a.mp4 | 0.1 | 2 |
| clip_b.mp4 | {REL}/clip_b.mp4 | 0.1 | 2 |
| clip_a_re.mp4 | {REL}/clip_a_re.mp4 | 0.1 | 2 |
| clip_a_copy.mp4 | {REL}/clip_a_copy.mp4 | 0.1 | 2 |

## Group B: projects

## Group C: uncategorized

| File | Path | Size (MB) | Duration (s) | Probable duplicate of |
| --- | --- | --- | --- | --- |
| deadbeef.mp4 | ~/workspace/user/media_library/video/de/deadbeef.mp4 | 0.1 | 2 | clip_a.mp4 |

## Largest files
"""
        (FIXTURES / "manifest.md").write_text(manifest)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(FIXTURES, ignore_errors=True)

    def test_parse_group_a(self):
        rows = data_prep.parse_manifest_group_a(FIXTURES / "manifest.md")
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["path"].endswith(".mp4") for r in rows))

    def test_parse_duplicate_map(self):
        mapping = data_prep.parse_manifest_duplicate_map(FIXTURES / "manifest.md")
        self.assertEqual(mapping, {"deadbeef.mp4": "clip_a.mp4"})

    def test_dedupe_drops_exact_and_perceptual_copies(self):
        rows = data_prep.parse_manifest_group_a(FIXTURES / "manifest.md")
        kept, duplicates = data_prep.dedupe_clips(rows)
        kept_names = sorted(Path(c["path"]).name for c in kept)
        self.assertEqual(kept_names, ["clip_a.mp4", "clip_b.mp4"])
        self.assertEqual(len(duplicates), 2)
        reasons = {Path(d["path"]).name: d["reason"] for d in duplicates}
        self.assertIn("md5", reasons["clip_a_copy.mp4"])
        self.assertIn("perceptual", reasons["clip_a_re.mp4"])

    def test_run_prep_outputs(self):
        out = FIXTURES / "data_out"
        index = data_prep.run_prep(FIXTURES / "manifest.md", out,
                                   max_frames_per_clip=10)
        totals = index["totals"]
        self.assertEqual(totals["sources_seen"], 4)
        self.assertEqual(totals["clips_kept"], 2)
        self.assertEqual(totals["duplicates_dropped"], 2)
        self.assertGreater(totals["frames_extracted"], 0)
        kept = [c for c in index["clips"] if c["kept"]]
        for clip in kept:
            norm = Path(clip["normalized_clip"])
            self.assertTrue(norm.exists())
            info = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height", "-of", "json",
                 str(norm)], capture_output=True, text=True).stdout)
            self.assertEqual(info["streams"][0]["width"], 128)
            frames = sorted(Path(clip["frames_dir"]).glob("frame_*.png"))
            self.assertEqual(len(frames), clip["frame_count"])
            from PIL import Image
            self.assertEqual(Image.open(frames[0]).size, (64, 64))


if __name__ == "__main__":
    unittest.main()
