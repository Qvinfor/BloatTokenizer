import hashlib
import json
from pathlib import Path
import unittest
import curriculum_tokenizer as ct


class Vocabulary(unittest.TestCase):
    def test_packaged_files(self):
        for size in ("32k", "42k", "100k"):
            tok = ct.BloatTokenizer.load(size)
            folder = tok._files[0].parent
            expected = Path(__file__).resolve().parents[1] / "artifacts" / size
            manifest = json.loads((folder / "release_manifest.json").read_text())
            self.assertEqual(manifest, json.loads((expected / "release_manifest.json").read_text()))
            for name, sha in manifest["files_sha256"].items():
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), sha)
            self.assertEqual(len(tok), int(size[:-1]) * 1000)
            vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(vocab.values()), list(range(len(tok))))
            if size == "42k":
                self.assertEqual(tok.tokenizer_name, "BloatTokenizer42K")
                self.assertEqual(tok.segmentation, "min_tokens_v1")

    def test_unknown_size(self):
        with self.assertRaises(ValueError):
            ct.BloatTokenizer.load("72k")
