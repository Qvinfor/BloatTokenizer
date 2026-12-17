# Shared 42K and 100K control IDs

Byte IDs 0–255 stay fixed. The 32K release is unchanged. The tokenizer recognizes these markers literally. Encoding does not insert a beginning-of-text marker automatically.

| ID | Token |
|---:|---|
| 256 | `<\|endoftext\|>` |
| 257 | `<\|pad\|>` |
| 258 | `<\|system\|>` |
| 259 | `<\|user\|>` |
| 260 | `<\|assistant\|>` |
| 261 | `<\|end_turn\|>` |
| 262 | `<\|tool_call\|>` |
| 263 | `<\|end_tool_call\|>` |
| 264 | `<\|tool_result\|>` |
| 265 | `<\|end_tool_result\|>` |
| 266 | `<\|final\|>` |
| 267 | `<\|end_final\|>` |
| 268 | `<\|think\|>` |
| 269 | `<\|end_think\|>` |
| 270 | `<\|verify\|>` |
| 271 | `<\|end_verify\|>` |
| 272 | `<\|simulate\|>` |
| 273 | `<\|end_simulate\|>` |
| 274 | `<\|fim_prefix\|>` |
| 275 | `<\|fim_suffix\|>` |
| 276 | `<\|fim_middle\|>` |
| 277 | `<\|context\|>` |
| 278 | `<\|end_context\|>` |
| 279 | `<\|memory\|>` |
| 280 | `<\|end_memory\|>` |
| 281 | `<\|continue\|>` |
| 282 | `<\|beginoftext\|>` |
| 283 | `<\|developer\|>` |
| 284 | `<\|document\|>` |
| 285 | `<\|end_document\|>` |
| 286 | `<\|image\|>` |
| 287 | `<\|audio\|>` |
| 288 | `<\|code\|>` |
| 289 | `<\|end_code\|>` |

## Compression before and after

| Sample | 42K before | 42K after | 100K before | 100K after |
|---|---:|---:|---:|---:|
| English | 436,370 | 436,370 | 382,774 | 382,774 |
| Code | 326,244 | 326,244 | 281,087 | 281,087 |
| Math | 77,866 | 77,866 | 69,518 | 69,518 |
| Mixed total | 840,480 | 840,480 | 733,379 | 733,379 |
| External mixed | 456,467 | 456,467 | 403,648 | 403,648 |
| FLORES, 36 languages | 2,142,039 | 2,142,039 | 1,824,364 | 1,824,364 |

All 42,544 records decoded exactly under each configuration. The additional external sample contains XSum, CodeXGLUE and MATH-500 and is separate from the two bundled inputs. These measurements exclude automatic EOS insertion. Other inputs can change, especially literal control markers and removed phrases.

## Migration

Among the last 1,000 learned entries in each vocabulary, we selected the latest leaf merges unused in a separate 170-file training sample. We removed 10 at 42K and 13 at 100K, preserved the order of all surviving merges and remapped both parents of each rule. Training-stage metadata describes the original training runs.

[Migration data](special-token-migration.json) records the source hashes, removed IDs, per-domain results and shared ID map. Match special tokens by name. For each surviving learned ID, subtract the old learned start, add 290 and subtract the number of removed IDs below the old ID. Removed tokens require re-encoding. New tokens have no corresponding old model rows.
