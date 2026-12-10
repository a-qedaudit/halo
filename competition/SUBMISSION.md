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

Halo previously materialized raw text and moved it through multi-process Python workers before filtering, packing, and rewriting to disk. The new pipeline streams local Parquet shards and Arrow batches directly through Hugging Face’s Rust `encode_batch_fast` for all standard fast tokenizers (accelerating non-Qwen models such as Gemma 4 and GPT-OSS-20B without bypassing Hugging Face), and layers an exact C11 byte-level BPE encoder for compatible byte-BPE graphs with non-blocking startup. A native best-fit-decreasing packer and single-pass fingerprinting writer emit bit-identical document boundaries and token IDs directly to Hugging Face-compatible Arrow shards.

## Result

On `qwen3-4b-data-processing-cpu16` (16 pinned CPUs, CPU only, `Qwen/Qwen3-4B-Instruct-2507`, `HuggingFaceFW/fineweb-edu` `sample-10BT`, `seed: null`, 3 interleaved cold repeats + 1 discarded warm-up per side), whole-sample median throughput rose from **2,630.1 to 46,146.7 rows/s** (**17.545×**, `+1,654.5%`). Median launch-to-exit time fell from **66.1 to 29.7 s** (warm-up ratio **0.95**), and all four official kit checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).

- `whole sample`: `2,630.1` → `46,146.7 rows/s` (`17.545×`)

Supplementary official 16-CPU artifacts committed in `artifacts:` also pass all four checks on the same code: `qwen3-4b-tokenization-cpu16` (`16.604×`), `gemma4-26b-a4b-data-processing-cpu16` (`2.901×`, HF Rust fallback), and `gpt-oss-20b-data-processing-cpu16` (`2.393×`, HF Rust fallback).

## How to reproduce

From the checkout root inside the stock Halo 1.3.1 Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), run the following command. It uses 16 pinned CPUs (`gpus: 1` per CPU-row manifest rule, CPU only) and takes about 3 minutes from an empty cache including public downloads.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## What it builds on

Nothing beyond Halo’s existing stock dependencies (`datasets`, `pyarrow`, `tokenizers`, `transformers`, `trl`, and system `gcc`). All optimization code was written for this submission.

## Limits

Applies to raw-text preprocessing with standard Hugging Face fast tokenizers (streaming Arrow + HF Rust `encode_batch_fast` for all fast tokenizers; native C11 byte-level BPE for compatible byte-BPE graphs). Native packing and byte-BPE require GCC and writable executable scratch; otherwise Halo falls back cleanly. Chat-template and multimodal paths use their existing implementations.

## Acknowledgment

- Rules read and accepted by: @a-qedaudit, 2026-12-10
