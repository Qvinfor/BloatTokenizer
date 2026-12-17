# BloatTokenizer

A C++17 tokenizer with Python bindings and three local vocabularies. All model files are bundled.

~~~python
from bloat_tokenizer import BloatTokenizer

tok = BloatTokenizer.load("42k")  # "32k", "42k" or "100k"
text = "Hello, world!"
ids = tok.encode(text, add_special_tokens=False)
assert tok.decode(ids, skip_special_tokens=False) == text
~~~

Encoding appends an end-of-text token by default. Decoding skips special tokens by default.
Use the two flags above to preserve literal control markers and avoid adding an end token.
The 42k and 100k releases share 34 control IDs from 256 through 289. Their learned IDs changed in 0.4.0. Match the vocabulary to your model checkpoint.

~~~sh
bloat-tokenizer count --size 42k --input example.txt
~~~

Building from source requires Python 3.10 or later and a C++17 compiler.
