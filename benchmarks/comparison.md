# Tokenizer comparison

On mixed text, BloatTokenizer100K used 26.66% fewer tokens than cl100k_base. BloatTokenizer42K saved 15.95% and BloatTokenizer32K saved 0.26%. On FLORES, o200k_base used the fewest tokens.

| Model | English | Code | Math | Mixed | FLORES | Mixed MB/s |
|---|---:|---:|---:|---:|---:|---:|
| cl100k_base | 500,000 | 400,000 | 100,000 | 1,000,000 | 2,869,129 | 9.68 |
| o200k_base | 494,895 | 403,947 | 99,541 | 998,383 | 1,509,824 | 13.64 |
| BT32K | 522,543 | 374,068 | 100,805 | 997,416 | 4,939,055 | 10.38 |
| BT42K | 436,370 | 326,244 | 77,866 | 840,480 | 2,142,039 | 13.43 |
| BT100K | 382,774 | 281,087 | 69,518 | 733,379 | 1,824,364 | 10.72 |

## Method

Run the [single benchmark script](../benchmark.py) as described in the [README](../README.md). Each tokenizer encoded each record separately with no added EOS. The tiktoken baselines used ordinary text encoding. All five reproduced the full input text exactly. Mixed throughput divides 4.427375 MB by the median wall time of five warm passes in a single Python loop, excluding loading and decoding. Timing depends on hardware. The historical four-core benchmark used a different protocol. The frozen inputs have been used in prior comparisons and training overlap for the baselines is unknown. These scores measure token counts and encoding speed only.

## Input sources

The [mixed sample](mixed.jsonl.gz) contains 3,412 excerpts. The quotas use cl100k_base counts of 500,000 English, 400,000 code and 100,000 math tokens. Records retain source IDs, revisions, offsets and license metadata. English and math come from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath). Code comes from [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft). Refer to each repository and record for applicable terms.

The [multilingual sample](flores.jsonl.gz) contains 1,012 devtest sentences in each of 36 languages from [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) by the NLLB Team. The selected records are repackaged in JSONL with source URLs and language codes. See [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## FLORES tokens by language

| Language | cl100k_base | o200k_base | BT32K | BT42K | BT100K |
|---|---:|---:|---:|---:|---:|
| ar | 82,288 | 37,117 | 169,264 | 61,454 | 51,992 |
| bg | 71,509 | 46,038 | 163,435 | 62,425 | 53,127 |
| bn | 157,626 | 45,592 | 343,464 | 71,415 | 58,332 |
| cs | 57,116 | 42,911 | 76,672 | 53,292 | 46,030 |
| da | 44,244 | 37,486 | 57,204 | 45,838 | 40,933 |
| de | 43,103 | 35,224 | 63,489 | 52,000 | 45,628 |
| el | 139,449 | 57,519 | 247,948 | 81,399 | 66,933 |
| es | 41,974 | 35,415 | 58,386 | 48,939 | 43,060 |
| fa | 88,513 | 41,116 | 170,903 | 60,790 | 50,191 |
| fi | 54,197 | 41,958 | 67,158 | 53,953 | 47,494 |
| fr | 43,710 | 36,808 | 59,940 | 50,125 | 44,049 |
| hi | 129,364 | 42,292 | 255,899 | 83,307 | 66,734 |
| hr | 50,074 | 39,758 | 66,443 | 50,870 | 45,201 |
| hu | 58,412 | 48,209 | 78,804 | 58,066 | 49,930 |
| id | 42,162 | 33,570 | 59,320 | 48,268 | 43,191 |
| it | 44,594 | 39,479 | 58,434 | 50,196 | 45,051 |
| ja | 61,583 | 44,559 | 128,539 | 56,766 | 47,742 |
| kn | 240,818 | 52,975 | 284,306 | 78,617 | 62,770 |
| ko | 64,338 | 39,566 | 154,795 | 62,445 | 51,051 |
| lt | 59,503 | 45,032 | 71,182 | 53,713 | 47,790 |
| ml | 242,932 | 52,584 | 409,905 | 81,788 | 67,401 |
| nl | 43,583 | 33,514 | 57,698 | 47,526 | 42,015 |
| no | 42,442 | 36,254 | 56,524 | 44,915 | 40,056 |
| pl | 52,026 | 44,032 | 81,610 | 57,712 | 50,276 |
| pt | 40,179 | 32,922 | 58,194 | 47,381 | 42,574 |
| ro | 51,012 | 43,866 | 70,383 | 53,048 | 47,777 |
| ru | 66,928 | 38,188 | 175,619 | 66,062 | 55,570 |
| sk | 57,882 | 45,067 | 76,036 | 54,631 | 47,995 |
| sr | 78,865 | 47,827 | 160,007 | 61,969 | 53,532 |
| sv | 42,861 | 36,287 | 58,219 | 45,630 | 40,635 |
| ta | 207,772 | 53,199 | 420,063 | 78,475 | 62,380 |
| tr | 52,222 | 38,458 | 78,247 | 55,377 | 47,722 |
| uk | 80,652 | 47,004 | 175,651 | 66,892 | 57,312 |
| ur | 117,958 | 44,413 | 183,739 | 71,568 | 60,070 |
| vi | 66,427 | 40,030 | 129,075 | 69,356 | 55,771 |
| zh | 50,811 | 33,555 | 112,500 | 55,831 | 46,049 |
