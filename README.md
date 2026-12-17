---
license: apache-2.0
tags:
  - tokenizer
  - bpe
  - multilingual
  - code
---

# BloatTokenizer

Three byte-level tokenizers share one C++17 engine. The Python package includes the vocabularies and merge rules for offline use.

| Release | Vocabulary | Special IDs | Encoding |
|---|---:|---|---|
| BloatTokenizer32K | 32,000 | 256–271 | Byte pair encoding |
| BloatTokenizer42K | 42,000 | 256–289 | Phrase blocks and minimum-token segmentation |
| BloatTokenizer100K | 100,000 | 256–289 | Phrase blocks and minimum-token segmentation |

**Checkpoint compatibility.** The 42K and 100K releases now share 34 special tokens. Learned IDs begin at 290. Keep the previous tokenizer with existing checkpoints or remap embeddings and output weights and re-encode the data. New special tokens need model training to acquire meaning. Image and audio markers are text placeholders.

[Shared special-token IDs and compression checks](benchmarks/special-tokens.md)

## Install from PyPI

```sh
pip install bloat-tokenizer
```

[BloatTokenizer on PyPI](https://pypi.org/project/bloat-tokenizer/) requires Python 3.10 or later. pip selects a compatible [prebuilt wheel](https://pypi.org/project/bloat-tokenizer/0.4.0/#files) when available. Source builds require a C++17 compiler.

## Quick start

```python
from bloat_tokenizer import BloatTokenizer

tok = BloatTokenizer.load("42k")
text = "Hello, world!"
ids = tok.encode(text, add_special_tokens=False)
assert tok.decode(ids, skip_special_tokens=False) == text
```

Encoding appends EOS by default and decoding skips special tokens. The example preserves literal special markers. The existing `from curriculum_tokenizer import CurriculumTokenizer` import also works.

## Load from a Hugging Face checkout

Clone this repository or download a snapshot with the Hugging Face Hub client. From the repository root, use the native loader to preserve the exact token IDs and phrase segmentation.

```python
from bloat_tokenizer import BloatTokenizer

tok = BloatTokenizer.from_pretrained("artifacts/42k")
```

The other folders are `artifacts/32k` and `artifacts/100k`. These files use BloatTokenizer's native format and require the package above. Transformers AutoTokenizer cannot read them directly.

## Install and test from a checkout

From the repository root, run these commands with a C++17 compiler available.

```sh
python -m pip install ./engine
bloat-tokenizer count --size 100k --input README.md
python -m unittest discover -s tests -v
```

## Reproduce the results

```sh
python -m pip install tiktoken==0.13.0
python benchmark.py --output my-results.json
```

The [benchmark script](benchmark.py) checks the bundled inputs and artifact hashes, tests exact decoding, and times five single-thread encoding passes. The first run needs internet access for the two tiktoken encodings unless cached. Use `--runs 0` for counts alone. The two frozen samples live in the repository, outside the Python distribution.

![42K token counts and encoding speed](Images/BT42K.svg)

![100K token counts and encoding speed](Images/BT100K.svg)

![Multilingual compression](Images/Multilingual.svg)

[Full comparison and data sources](benchmarks/comparison.md) · [Raw results](benchmarks/results.json)

## Build distributions

```sh
python -m pip install build
python -m build engine
```

Run the build with the adjacent `artifacts/` directory present. The resulting source archive is self-contained. Wheels include a native extension for the target Python and platform.

## License

[Apache License 2.0](LICENSE) for the engine and tokenizer releases. The benchmark inputs retain their source terms and attribution. See the [dataset notes](benchmarks/comparison.md).
