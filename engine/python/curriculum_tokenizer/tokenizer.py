"""
Python wrapper around the C++ tokenizer with Hugging Face PreTrainedTokenizer compatibility.
"""

import json
import os
from pathlib import Path
from typing import List, Union, Optional, Dict, Any

try:
    from ._cpp_tokenizer import Tokenizer as _CTokenizer
except ImportError:
    raise ImportError(
        "C++ extension not built. Run: "
        "pip install pybind11 && python setup.py build_ext --inplace"
    )


class CurriculumTokenizer:
    """
    Fast BPE tokenizer with curriculum training support.

    Compatible with Hugging Face Transformers tokenization interface.
    """

    def __init__(self, vocab_file: str, merges_file: str, **kwargs):
        """
        Args:
            vocab_file: Path to vocab.json
            merges_file: Path to merges.txt
            **kwargs: Additional config (special_tokens, etc.)
        """
        self._tok = _CTokenizer()

        vocab_path = os.path.abspath(vocab_file)
        merges_path = os.path.abspath(merges_file)

        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Vocab file not found: {vocab_path}")
        if not os.path.exists(merges_path):
            raise FileNotFoundError(f"Merges file not found: {merges_path}")

        self._files = (Path(vocab_path), Path(merges_path))
        ok = self._tok.load(vocab_path, merges_path)
        if not ok:
            raise RuntimeError("Failed to load tokenizer. Check vocab.json and merges.txt format.")

        # Load config
        self.vocab_size = self._tok.vocab_size()
        self.tokenizer_name = kwargs.get("tokenizer_name", "bloat-tokenizer")
        self.special_tokens = kwargs.get("special_tokens", ["<|endoftext|>"])
        self._tok.set_special_tokens(self.special_tokens)
        self._segmentation = kwargs.get("segmentation", "bpe")
        if self._segmentation not in ("bpe", "min_tokens_v1"):
            raise ValueError("segmentation must be 'bpe' or 'min_tokens_v1'")
        if self._segmentation != "bpe":
            self._tok.set_segmentation(self._segmentation)
        self._pre_tokenizer = kwargs.get("pre_tokenizer", "whitespace_prefix_v1")
        if self._pre_tokenizer != "whitespace_prefix_v1":
            self._tok.set_pre_tokenizer(self._pre_tokenizer)
        self._special_token_ids = {}
        for token in self.special_tokens:
            token_id = self._tok.token_to_id(token)
            if token_id >= 0:
                self._special_token_ids[token] = token_id
        self._special_id_set = frozenset(self._special_token_ids.values())

        # Build vocab mapping for Python access
        self._vocab = {}
        self._id_to_token = {}
        for i in range(self.vocab_size):
            token = self._tok.id_to_token(i)
            if token:
                self._vocab[token] = i
                self._id_to_token[i] = token

        # Special token IDs
        self.eos_token = kwargs.get("eos_token", "<|endoftext|>")
        eos_id = self._tok.token_to_id(self.eos_token)
        self.eos_token_id = eos_id if eos_id >= 0 else None
        self.pad_token = kwargs.get("pad_token", "<|endoftext|>")
        pad_id = self._tok.token_to_id(self.pad_token)
        self.pad_token_id = pad_id if pad_id >= 0 else None

    @classmethod
    def load(cls, size: str):
        """Load a bundled release by size, without a network request."""
        size = size.lower()
        if size not in ("32k", "42k", "100k"):
            raise ValueError("Choose 32k, 42k or 100k")
        package = Path(__file__).resolve().parent
        base = package / "artifacts"
        if not base.is_dir():
            base = package.parents[2] / "artifacts"
        return cls.from_pretrained(base / size)

    @classmethod
    def from_pretrained(cls, model_dir: str, **kwargs):
        """Load tokenizer from a directory containing vocab.json and merges.txt."""
        model_dir = Path(model_dir)
        vocab_file = model_dir / "vocab.json"
        merges_file = model_dir / "merges.txt"

        # Load config if present
        config_file = model_dir / "tokenizer_config.json"
        if config_file.exists():
            with open(config_file, encoding="utf-8") as f:
                config = json.load(f)
            kwargs = {**config, **kwargs}

        return cls(str(vocab_file), str(merges_file), **kwargs)

    @property
    def segmentation(self) -> str:
        """The encoding strategy selected when the tokenizer was loaded."""
        return self._segmentation

    def encode(
        self,
        text: Union[str, List[str]],
        add_special_tokens: bool = True,
        **kwargs
    ) -> Union[List[int], Dict[str, List[int]]]:
        """
        Encode text to token IDs.

        Args:
            text: String or list of strings to encode
            add_special_tokens: Whether to add EOS token

        Returns:
            List of token IDs, or dict with "input_ids" key (HF style)
        """
        if isinstance(text, list):
            return self.encode_batch(text, add_special_tokens=add_special_tokens)

        ids = self._tok.encode(text)

        if add_special_tokens and self.eos_token_id is not None:
            ids.append(self.eos_token_id)

        return ids

    def encode_batch(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        **kwargs
    ) -> Dict[str, List[List[int]]]:
        """Batch encode multiple texts."""
        results = self._tok.encode_batch(texts)

        if add_special_tokens and self.eos_token_id is not None:
            for ids in results:
                ids.append(self.eos_token_id)

        return {"input_ids": results}

    def decode(
        self,
        ids: Union[List[int], List[List[int]]],
        skip_special_tokens: bool = True,
        **kwargs
    ) -> Union[str, List[str]]:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs or batch of lists
            skip_special_tokens: Whether to remove special tokens

        Returns:
            Decoded string or list of strings
        """
        if ids and isinstance(ids[0], list):
            return [self.decode_single(seq, skip_special_tokens) for seq in ids]

        return self.decode_single(ids, skip_special_tokens)

    def decode_single(self, ids: List[int], skip_special_tokens: bool) -> str:
        """Decode a single sequence."""
        if skip_special_tokens and self._special_id_set:
            ids = [id for id in ids if id not in self._special_id_set]

        return self._tok.decode(ids)

    def __call__(self, text: Union[str, List[str]], **kwargs):
        """Hugging Face style __call__ method."""
        result = self.encode(text, **kwargs)

        if isinstance(result, dict):
            return result

        return {"input_ids": result}

    def convert_tokens_to_ids(self, tokens: Union[str, List[str]]) -> Union[int, List[int]]:
        """Convert token strings to IDs."""
        fallback = self.eos_token_id if self.eos_token_id is not None else 0
        if isinstance(tokens, str):
            native_id = self._tok.token_to_id(tokens)
            if native_id >= 0:
                return native_id
            return self._vocab.get(tokens, fallback)
        return [self.convert_tokens_to_ids(token) for token in tokens]

    def convert_ids_to_tokens(self, ids: Union[int, List[int]]) -> Union[str, List[str]]:
        """Convert IDs to token strings."""
        if isinstance(ids, int):
            return self._id_to_token.get(ids, "")
        return [self._id_to_token.get(i, "") for i in ids]

    def save_pretrained(self, save_dir: str):
        """Save tokenizer files to a directory."""
        os.makedirs(save_dir, exist_ok=True)

        config = {
            "tokenizer_name": self.tokenizer_name,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "segmentation": self.segmentation,
            "pre_tokenizer": self._pre_tokenizer,
            "eos_token": self.eos_token,
            "pad_token": self.pad_token,
        }

        with open(os.path.join(save_dir, "tokenizer_config.json"), "w") as f:
            json.dump(config, f, indent=2)

        from shutil import copyfile
        for src in self._files:
            dest = Path(save_dir) / src.name
            if src.resolve() != dest.resolve():
                copyfile(src, dest)

    def __len__(self):
        return self.vocab_size

    def __repr__(self):
        return f"CurriculumTokenizer(vocab_size={self.vocab_size})"
