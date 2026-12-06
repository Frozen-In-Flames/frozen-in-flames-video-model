"""Per-character registry: isolation, keying, consent, revocation, purge.

The app is multi-character from the start. Every enrolled character owns an
isolated directory tree (data, checkpoints, outputs) and its own key. No
code path in this project reads another character's data: training and
generation always resolve exactly one character and refuse to run when that
character is not active.

Phase one boundary, stated plainly: the registry mechanics here are built
and tested, but the production enrollment layer is not. In production the
owner's passkey authenticates enrollment and unwraps the per-character key.
Phase one stands in a local key file per character with the same interface
(enroll, verify, revoke, purge). DESIGN.md labels the passkey enrollment
layer UNPROVEN.
"""

import hashlib
import hmac
import json
import os
import secrets
import shutil
import time
from pathlib import Path


class CharacterError(Exception):
    pass


def character_dir(root, character_id):
    return Path(root) / "characters" / character_id


def key_path(root, character_id):
    return Path(root) / "keys" / f"{character_id}.key"


def _fingerprint(secret_bytes):
    return hashlib.sha256(secret_bytes).hexdigest()


def enroll(root, character_id, display_name):
    """Create an isolated character tree and its key. Returns the record."""
    cdir = character_dir(root, character_id)
    if cdir.exists():
        raise CharacterError(f"character already enrolled: {character_id}")
    for sub in ("data", "checkpoints", "outputs"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)
    secret = secrets.token_bytes(32)
    kpath = key_path(root, character_id)
    kpath.parent.mkdir(parents=True, exist_ok=True)
    kpath.write_bytes(secret)
    os.chmod(kpath, 0o600)
    record = {
        "character_id": character_id,
        "display_name": display_name,
        "status": "active",
        "key_fingerprint": _fingerprint(secret),
        "consent": {
            "train_on_own_data": True,
            "allow_shared_training": False,
        },
        "enrolled_at": int(time.time()),
    }
    (cdir / "character.json").write_text(json.dumps(record, indent=2))
    return record


def load_character(root, character_id):
    path = character_dir(root, character_id) / "character.json"
    if not path.exists():
        raise CharacterError(f"unknown character: {character_id}")
    return json.loads(path.read_text())


def require_active(root, character_id):
    record = load_character(root, character_id)
    if record["status"] != "active":
        raise CharacterError(
            f"character {character_id} is {record['status']}; refusing to run")
    if not record["consent"].get("train_on_own_data", False):
        raise CharacterError(
            f"character {character_id} has not consented to training on its data")
    return record


def verify_key(root, character_id, presented_secret):
    """Check a presented key against the stored fingerprint, constant time."""
    record = load_character(root, character_id)
    return hmac.compare_digest(_fingerprint(presented_secret),
                               record["key_fingerprint"])


def revoke(root, character_id):
    """End enrollment. Data is retained, sealed, until an explicit purge."""
    record = load_character(root, character_id)
    record["status"] = "revoked"
    path = character_dir(root, character_id) / "character.json"
    path.write_text(json.dumps(record, indent=2))
    return record


def purge(root, character_id):
    """Remove the character's data, checkpoints, outputs, and key entirely."""
    cdir = character_dir(root, character_id)
    kpath = key_path(root, character_id)
    removed = []
    if cdir.exists():
        shutil.rmtree(cdir)
        removed.append(str(cdir))
    if kpath.exists():
        kpath.unlink()
        removed.append(str(kpath))
    return removed


def list_characters(root):
    base = Path(root) / "characters"
    if not base.exists():
        return []
    out = []
    for cdir in sorted(base.iterdir()):
        record_file = cdir / "character.json"
        if record_file.exists():
            out.append(json.loads(record_file.read_text()))
    return out


def data_dir(root, character_id):
    return character_dir(root, character_id) / "data"


def checkpoints_dir(root, character_id):
    return character_dir(root, character_id) / "checkpoints"


def outputs_dir(root, character_id):
    return character_dir(root, character_id) / "outputs"
