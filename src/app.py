"""Single command line entry point for the offline video model app.

The app is multi-character: every command names a character (default:
frozen-in-flames, the first enrolled character and the demonstration), and
all data, checkpoints, and outputs resolve inside that character's isolated
tree. Training and generation refuse to run for a revoked character.

Usage:
  python3 -m src.app enroll  --character <id> --name "Display Name"
  python3 -m src.app prep    --manifest <corpus manifest> [--character <id>]
  python3 -m src.app train   [--character <id>] [--epochs N]
  python3 -m src.app gen     [--character <id>] [--mode interp|walk|prompt]
  python3 -m src.app revoke  --character <id>
  python3 -m src.app purge   --character <id> --yes
  python3 -m src.app characters

Everything runs locally on CPU. No step opens a network connection.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import characters
import data_prep
import generate
import train

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHARACTER = "frozen-in-flames"
DEFAULT_NAME = "Frozen In Flames"


def ensure_tenant_one():
    """Enroll the demonstration character if the registry is empty."""
    if not (characters.character_dir(ROOT, DEFAULT_CHARACTER) / "character.json").exists():
        characters.enroll(ROOT, DEFAULT_CHARACTER, DEFAULT_NAME)


def main():
    ap = argparse.ArgumentParser(prog="fif-video", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enroll", help="enroll a character with its own key and tree")
    e.add_argument("--character", required=True)
    e.add_argument("--name", required=True)

    p = sub.add_parser("prep", help="build a character's training dataset from the manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--character", default=DEFAULT_CHARACTER)
    p.add_argument("--max-frames-per-clip", type=int, default=120)

    t = sub.add_parser("train", help="train a character's frame model on its own frames")
    t.add_argument("--character", default=DEFAULT_CHARACTER)
    t.add_argument("--epochs", type=int, default=25)

    g = sub.add_parser("gen", help="generate a video offline for a character")
    g.add_argument("--character", default=DEFAULT_CHARACTER)
    g.add_argument("--mode", choices=["interp", "walk", "prompt"], default="interp")
    g.add_argument("--image-a", default=None)
    g.add_argument("--image-b", default=None)
    g.add_argument("--prompt", default=None)
    g.add_argument("--steps", type=int, default=48)
    g.add_argument("--out", default=None)

    r = sub.add_parser("revoke", help="revoke a character's enrollment (data sealed)")
    r.add_argument("--character", required=True)

    pu = sub.add_parser("purge", help="delete a character's data, model, and key")
    pu.add_argument("--character", required=True)
    pu.add_argument("--yes", action="store_true")

    sub.add_parser("characters", help="list enrolled characters")

    args = ap.parse_args()

    if args.cmd == "enroll":
        record = characters.enroll(ROOT, args.character, args.name)
        print(json.dumps(record, indent=2))
        return
    if args.cmd == "characters":
        print(json.dumps(characters.list_characters(ROOT), indent=2))
        return
    if args.cmd == "revoke":
        print(json.dumps(characters.revoke(ROOT, args.character), indent=2))
        return
    if args.cmd == "purge":
        if not args.yes:
            raise SystemExit("purge is irreversible; pass --yes to confirm")
        print(json.dumps({"purged": characters.purge(ROOT, args.character)}, indent=2))
        return

    ensure_tenant_one()
    characters.require_active(ROOT, args.character)
    cdata = characters.data_dir(ROOT, args.character)
    cckpt = characters.checkpoints_dir(ROOT, args.character)

    if args.cmd == "prep":
        index = data_prep.run_prep(args.manifest, cdata, args.max_frames_per_clip)
        print(json.dumps(index["totals"], indent=2))
    elif args.cmd == "train":
        metrics = train.train(cdata, cckpt, epochs=args.epochs)
        print(json.dumps(metrics, indent=2))
    else:
        ckpt_path = cckpt / "frame_vae.pt"
        index_path = cdata / "dataset_index.json"
        out = Path(args.out) if args.out else (
            characters.outputs_dir(ROOT, args.character) / "sample.mp4")
        model, ckpt = generate.load_model(ckpt_path)
        size = ckpt["img_size"]
        if args.mode == "interp":
            if args.image_a and args.image_b:
                fa, fb = Path(args.image_a), Path(args.image_b)
            else:
                fa, fb = generate.pick_default_pair(index_path)
            frames = generate.interp_frames(
                model, generate.load_frame_tensor(fa, size),
                generate.load_frame_tensor(fb, size), args.steps)
        elif args.mode == "walk":
            seed = Path(args.image_a) if args.image_a else generate.pick_default_pair(index_path)[0]
            frames = generate.walk_frames(
                model, generate.load_frame_tensor(seed, size), args.steps)
        else:
            seed = generate.prompt_seed_frame(args.prompt or "", index_path)
            frames = generate.walk_frames(
                model, generate.load_frame_tensor(seed, size), args.steps)
        out_path = generate.assemble_video(frames, out)
        print(json.dumps({"output": str(out_path), **generate.probe_video(out_path)},
                         indent=2))


if __name__ == "__main__":
    main()
