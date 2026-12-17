"""Run with python benchmark.py after installing ./engine and tiktoken."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import tiktoken
from bloat_tokenizer import BloatTokenizer

ROOT = Path(__file__).resolve().parent
INPUTS = {
    "mixed": "e1976a00ce6d06d05b51c490585b1b56fc8e0ca9228a45bff4a224025455945f",
    "flores": "2a4847d01a391b1c93d9fb4d41463b665393fb0d3df100cec4780c0bd0d77eba",
}


def records(name):
    raw = gzip.decompress((ROOT / "benchmarks" / (name + ".jsonl.gz")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != INPUTS[name]:
        raise ValueError(f"Unexpected {name} input hash")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def models():
    for name in ("cl100k_base", "o200k_base"):
        enc = tiktoken.get_encoding(name)
        yield name, enc.encode_ordinary, enc.decode
    for size in ("32k", "42k", "100k"):
        path = ROOT / "artifacts" / size
        hashes = json.loads((path / "release_manifest.json").read_text())["files_sha256"]
        for file, expected in hashes.items():
            if hashlib.sha256((path / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed artifact: {size}/{file}")
        tokenizer = BloatTokenizer.from_pretrained(path)
        yield ("BT" + size.upper(),
               lambda text: tokenizer.encode(text, add_special_tokens=False),
               lambda ids: tokenizer.decode(ids, skip_special_tokens=False))


def measure(rows, encode, decode):
    counts = Counter()
    for i, row in enumerate(rows):
        ids = encode(row["text"])
        if decode(ids) != row["text"]:
            raise ValueError(f"Round trip failed at record {i}")
        counts[row["domain"]] += len(ids)
    return dict(total=sum(counts.values()), **dict(sorted(counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5, help="Timed passes, 0 skips timing")
    parser.add_argument("--output", type=Path, help="Write detailed results to JSON")
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("--runs must be nonnegative")
    data = {name: records(name) for name in INPUTS}
    texts = [r["text"] for r in data["mixed"]]
    mb = sum(len(t.encode()) for t in texts) / 1e6
    result = {"inputs": INPUTS, "python": platform.python_version(), "platform": platform.platform(),
              "tiktoken": tiktoken.__version__, "runs": args.runs, "models": {}}
    print("Model             English       Code       Math      Mixed     FLORES     MB/s")
    for name, encode, decode in models():
        stats = {key: measure(rows, encode, decode) for key, rows in data.items()}
        times = []
        for _ in range(args.runs):
            start = perf_counter()
            total = sum(len(encode(text)) for text in texts)
            times.append(perf_counter() - start)
            if total != stats["mixed"]["total"]:
                raise ValueError("Inconsistent token count")
        speed = mb / median(times) if times else None
        result["models"][name] = dict(**stats, seconds=times, mb_s=speed)
        nums = [stats["mixed"][k] for k in ("english", "code", "math", "total")]
        nums.append(stats["flores"]["total"])
        print(f"{name:14}" + "".join(f"{n:11,}" for n in nums)
              + (f"{speed:9.2f}" if times else "        -"), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
