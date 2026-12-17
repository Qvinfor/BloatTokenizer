import json
import unittest
from bloat_tokenizer import BloatTokenizer


class SpecialTokens(unittest.TestCase):
    def test_all_reserved_ids(self):
        for size, count in (("32k", 16), ("42k", 34), ("100k", 34)):
            tok = BloatTokenizer.load(size)
            path = tok._files[0].parent / "release_manifest.json"
            reserved = json.loads(path.read_text())["special_tokens"]
            self.assertEqual(sorted(reserved.values()), list(range(256, 256 + count)))
            for token, i in reserved.items():
                self.assertEqual(tok.encode(token, add_special_tokens=False), [i])
                self.assertEqual(tok.decode([i], skip_special_tokens=False), token)
                self.assertEqual(tok.decode([i]), "")

    def test_shared_layout(self):
        names = [
            "<|endoftext|>",
            "<|pad|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end_turn|>",
            "<|tool_call|>",
            "<|end_tool_call|>",
            "<|tool_result|>",
            "<|end_tool_result|>",
            "<|final|>",
            "<|end_final|>",
            "<|think|>",
            "<|end_think|>",
            "<|verify|>",
            "<|end_verify|>",
            "<|simulate|>",
            "<|end_simulate|>",
            "<|fim_prefix|>",
            "<|fim_suffix|>",
            "<|fim_middle|>",
            "<|context|>",
            "<|end_context|>",
            "<|memory|>",
            "<|end_memory|>",
            "<|continue|>",
            "<|beginoftext|>",
            "<|developer|>",
            "<|document|>",
            "<|end_document|>",
            "<|image|>",
            "<|audio|>",
            "<|code|>",
            "<|end_code|>",
        ]
        for size in ("42k", "100k"):
            tok = BloatTokenizer.load(size)
            self.assertEqual(tok.convert_tokens_to_ids(names), list(range(256, 290)))
            self.assertEqual(tok.encode("".join(names), add_special_tokens=False),
                             list(range(256, 290)))
