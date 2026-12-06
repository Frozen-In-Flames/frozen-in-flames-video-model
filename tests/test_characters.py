"""Tests for the character registry: isolation, keying, consent, lifecycle."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import characters


class TestCharacters(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_enroll_creates_isolated_tree_and_key(self):
        record = characters.enroll(self.root, "alice", "Alice")
        cdir = characters.character_dir(self.root, "alice")
        for sub in ("data", "checkpoints", "outputs"):
            self.assertTrue((cdir / sub).is_dir())
        self.assertTrue(characters.key_path(self.root, "alice").exists())
        self.assertEqual(record["status"], "active")
        # Consent defaults: own data yes, shared training no.
        self.assertTrue(record["consent"]["train_on_own_data"])
        self.assertFalse(record["consent"]["allow_shared_training"])
        # The record stores a fingerprint, never the key itself.
        secret = characters.key_path(self.root, "alice").read_bytes()
        self.assertNotIn(secret.hex(), json.dumps(record))
        self.assertTrue(characters.verify_key(self.root, "alice", secret))
        self.assertFalse(characters.verify_key(self.root, "alice", b"wrong"))

    def test_two_characters_are_fully_isolated(self):
        characters.enroll(self.root, "alice", "Alice")
        characters.enroll(self.root, "bob", "Bob")
        a_key = characters.key_path(self.root, "alice").read_bytes()
        b_key = characters.key_path(self.root, "bob").read_bytes()
        self.assertNotEqual(a_key, b_key)
        self.assertFalse(characters.verify_key(self.root, "bob", a_key))
        self.assertNotEqual(characters.data_dir(self.root, "alice"),
                            characters.data_dir(self.root, "bob"))
        ids = [c["character_id"] for c in characters.list_characters(self.root)]
        self.assertEqual(ids, ["alice", "bob"])

    def test_double_enroll_rejected(self):
        characters.enroll(self.root, "alice", "Alice")
        with self.assertRaises(characters.CharacterError):
            characters.enroll(self.root, "alice", "Alice Again")

    def test_revoke_blocks_require_active(self):
        characters.enroll(self.root, "alice", "Alice")
        characters.require_active(self.root, "alice")
        characters.revoke(self.root, "alice")
        with self.assertRaises(characters.CharacterError):
            characters.require_active(self.root, "alice")
        # Revoked data is sealed, not deleted.
        self.assertTrue(characters.character_dir(self.root, "alice").exists())

    def test_purge_removes_everything(self):
        characters.enroll(self.root, "alice", "Alice")
        data_file = characters.data_dir(self.root, "alice") / "frames.bin"
        data_file.write_bytes(b"frames")
        removed = characters.purge(self.root, "alice")
        self.assertEqual(len(removed), 2)
        self.assertFalse(characters.character_dir(self.root, "alice").exists())
        self.assertFalse(characters.key_path(self.root, "alice").exists())
        with self.assertRaises(characters.CharacterError):
            characters.load_character(self.root, "alice")

    def test_unknown_character_rejected(self):
        with self.assertRaises(characters.CharacterError):
            characters.require_active(self.root, "nobody")


if __name__ == "__main__":
    unittest.main()
