import unittest
from bloat_tokenizer import BloatTokenizer


class RoundTrip(unittest.TestCase):
    def test_batch_and_single(self):
        texts = ["", " \t\r\n", "Hello, world!", "नमस्ते 世界 🌍", "one\x00two",
                 "def f(n):\n    return n + 1", r"\frac{a}{b}", "long " * 4000]
        for size in ("32k", "42k", "100k"):
            tok = BloatTokenizer.load(size)
            ids = tok.encode_batch(texts, add_special_tokens=False)["input_ids"]
            self.assertEqual(ids, [tok.encode(t, add_special_tokens=False) for t in texts])
            self.assertEqual(tok.decode(ids, skip_special_tokens=False), texts)
            self.assertEqual(tok.encode("hello")[-1], 256)
