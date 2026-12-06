"""Data preparation: corpus manifest in, normalized training data out.

Pipeline:
1. Parse Group A (personal captures and exports) from the corpus manifest.
2. Deduplicate. Exact copies fall to an MD5 check. Near copies fall to a
   perceptual check: three sample frames per clip are reduced to 64-bit
   average hashes, and a clip whose samples all match a kept clip is a
   duplicate. The manifest's own duplicate map (Group C) names the media
   library copies; those paths are never ingested, and this module asserts
   that as an invariant.
3. Normalize each kept clip with ffmpeg to a fixed frame rate and square
   resolution, then extract training frames at the model frame size.

Output: normalized clips, PNG frames, and dataset_index.json describing
every source clip, kept or dropped, with the reason.
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

HASH_THRESHOLD = 6  # max Hamming distance (of 64 bits) for a frame match


def _section(text, start_marker, end_marker):
    start = text.index(start_marker)
    end = text.index(end_marker, start) if end_marker else len(text)
    return text[start:end]


def parse_manifest_group_a(manifest_path):
    """Return the Group A rows of the corpus manifest as dicts."""
    text = Path(manifest_path).read_text(encoding="utf-8")
    group_a = _section(text, "## Group A", "## Group B")
    rows = []
    for line in group_a.splitlines():
        m = re.search(r"(~/workspace/[^|]+?\.mp4)", line)
        if m:
            rows.append({"path": str(Path(m.group(1)).expanduser())})
    return rows


def parse_manifest_duplicate_map(manifest_path):
    """Return {media library copy file name: canonical Group A file name}."""
    text = Path(manifest_path).read_text(encoding="utf-8")
    group_c = _section(text, "## Group C", "## Largest files")
    mapping = {}
    for line in group_c.splitlines():
        cells = [c.strip() for c in line.split("|")]
        # cells: ['', file, path, size, duration, duplicate of, '']
        if len(cells) >= 7 and cells[1].endswith(".mp4") and cells[5].endswith(".mp4"):
            mapping[cells[1]] = cells[5]
    return mapping


def tags_for(path):
    name = Path(path).name.lower()
    tags = ["clip"]
    if "screenrecording" in name:
        tags += ["screen", "recording"]
    if "exported" in name:
        tags += ["exported"]
    if "rpreplay" in name or "replay" in name:
        tags += ["replay", "capture"]
    return tags


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def average_hash(image_path, size=8):
    """64-bit average hash of an image: robust to re-encoding, not to edits."""
    from PIL import Image
    img = Image.open(image_path).convert("L").resize((size, size))
    pixels = list(img.getdata())
    mean = sum(pixels) / len(pixels)
    value = 0
    for p in pixels:
        value = (value << 1) | (1 if p > mean else 0)
    return value


def sample_hashes(path, duration, fractions=(0.1, 0.5, 0.9)):
    """Average hashes of frames sampled across the clip."""
    hashes = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, frac in enumerate(fractions):
            frame = Path(tmp) / f"sample_{i}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{duration * frac:.2f}",
                 "-i", str(path), "-frames:v", "1", str(frame)],
                check=True)
            hashes.append(average_hash(frame))
    return hashes


def hamming(a, b):
    return bin(a ^ b).count("1")


def hashes_match(hashes_a, hashes_b, threshold=HASH_THRESHOLD):
    """True when every sample of A has a near match among the samples of B."""
    return all(min(hamming(a, b) for b in hashes_b) <= threshold for a in hashes_a)


def dedupe_clips(clips):
    """Split manifest rows into kept clips and duplicates with reasons.

    Each input dict gains md5 and sample_hashes. Kept clips are returned in
    manifest order; duplicates record duplicate_of (the kept source name).
    """
    kept, duplicates = [], []
    seen_md5 = {}
    for clip in clips:
        path = clip["path"]
        clip["md5"] = file_md5(path)
        if clip["md5"] in seen_md5:
            clip["duplicate_of"] = Path(seen_md5[clip["md5"]]).name
            clip["reason"] = "exact copy (md5 match)"
            duplicates.append(clip)
            continue
        duration = probe_duration(path)
        clip["duration_s"] = round(duration, 2)
        clip["sample_hashes"] = sample_hashes(path, duration)
        match = None
        for other in kept:
            if hashes_match(clip["sample_hashes"], other["sample_hashes"]):
                match = other
                break
        if match is not None:
            clip["duplicate_of"] = Path(match["path"]).name
            clip["reason"] = "perceptual duplicate (sample frame hashes match)"
            duplicates.append(clip)
            continue
        seen_md5[clip["md5"]] = path
        kept.append(clip)
    return kept, duplicates


def normalize_clip(src, dst, fps=config.CLIP_FPS, size=config.CLIP_SIZE):
    """Re-encode to fixed fps and square resolution, audio dropped."""
    vf = (f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,"
          f"crop={size}:{size}")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, "-an",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst)],
        check=True)


def extract_frames(clip_path, out_dir, duration, max_frames,
                   fps=config.CLIP_FPS, size=config.FRAME_SIZE):
    """Extract PNG training frames, capped per clip, evenly spread."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_fps = min(float(fps), max_frames / max(duration, 0.1))
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(clip_path),
         "-vf", f"fps={eff_fps:.4f},scale={size}:{size}",
         str(out_dir / "frame_%04d.png")],
        check=True)
    frames = sorted(out_dir.glob("frame_*.png"))
    return frames[:max_frames]


def run_prep(manifest_path, data_dir, max_frames_per_clip=config.MAX_FRAMES_PER_CLIP):
    data_dir = Path(data_dir)
    clips_dir = data_dir / "clips"
    frames_root = data_dir / "frames"
    clips_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    rows = parse_manifest_group_a(manifest_path)
    dup_map = parse_manifest_duplicate_map(manifest_path)
    for row in rows:
        assert "media_library" not in row["path"], (
            "Group A must never ingest a media library duplicate copy")

    kept, duplicates = dedupe_clips(rows)

    index = {"manifest": str(manifest_path),
             "duplicate_map_entries": len(dup_map),
             "clips": [], "totals": {}}
    total_frames = 0
    for i, clip in enumerate(kept):
        clip_id = f"clip_{i:03d}"
        norm_path = clips_dir / f"{clip_id}.mp4"
        normalize_clip(clip["path"], norm_path)
        frames = extract_frames(norm_path, frames_root / clip_id,
                                clip["duration_s"], max_frames_per_clip)
        total_frames += len(frames)
        index["clips"].append({
            "clip_id": clip_id,
            "source_path": clip["path"],
            "source_name": Path(clip["path"]).name,
            "kept": True,
            "md5": clip["md5"],
            "sample_hashes": [f"{h:016x}" for h in clip["sample_hashes"]],
            "tags": tags_for(clip["path"]),
            "duration_s": clip["duration_s"],
            "normalized_clip": str(norm_path),
            "frames_dir": str(frames_root / clip_id),
            "frame_count": len(frames),
        })
    for clip in duplicates:
        index["clips"].append({
            "clip_id": None,
            "source_path": clip["path"],
            "source_name": Path(clip["path"]).name,
            "kept": False,
            "duplicate_of": clip.get("duplicate_of"),
            "reason": clip.get("reason"),
            "md5": clip["md5"],
            "tags": tags_for(clip["path"]),
        })
    index["totals"] = {
        "sources_seen": len(rows),
        "clips_kept": len(kept),
        "duplicates_dropped": len(duplicates),
        "frames_extracted": total_frames,
    }
    (data_dir / "dataset_index.json").write_text(json.dumps(index, indent=2))
    return index


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Prepare training data from the corpus manifest.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-frames-per-clip", type=int,
                    default=config.MAX_FRAMES_PER_CLIP)
    args = ap.parse_args()
    index = run_prep(args.manifest, args.out, args.max_frames_per_clip)
    print(json.dumps(index["totals"], indent=2))


if __name__ == "__main__":
    main()
