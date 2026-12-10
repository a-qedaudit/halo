# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: data-processing
- Reference row: qwen3-4b-data-processing-cpu16
- Best-use tracks: Modal and Lovable
- Team lead: @a-qedaudit
- Branch of the public fork that holds the final code: work

## What changed and why

Halo previously materialized raw text and moved it through Python workers before packing. The new path streams Parquet text into Arrow buffers and uses a native byte-level BPE encoder for compatible tokenizer graphs. A native best-fit-decreasing packer writes the same document boundaries and token IDs directly to Hugging Face-compatible Arrow shards.

## Result

The whole-sample median rose from **2,458.9 to 29,112.1 input rows/s**, an **11.840×** speedup on 16 pinned CPUs. Each side ran one discarded warm-up and three interleaved cold repeats. Median launch-to-exit time fell from 71.7 to 32.5 seconds. The official kit passed the input, batch-digest, cold-launch and whole-launch checks. The primary and supplementary measurements are in the manifest’s artifact paths.

## How to reproduce

From the checkout root inside the stock Halo 1.3.1 Hopper image, run the following command. The benchmark uses 16 pinned CPUs. Allow about three minutes for a cold invocation including public downloads.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## What it builds on

The optimization was written for this submission. It uses Halo’s existing Hugging Face, PyArrow and TRL dependencies.

## Limits

Applies to raw text with a supported byte-level BPE tokenizer graph. Other graphs use Hugging Face. Native preprocessing requires GCC and writable executable scratch. Chat-template and multimodal paths use their existing implementations.

## Acknowledgment

- Rules read and accepted by: @a-qedaudit, 2026-12-10
