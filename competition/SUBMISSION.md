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

Halo previously decoded local Parquet files sequentially through a single row-group stream, redundantly reconstructed local Transformers BPE tables via Python JSON parsing, and moved raw text through multi-process Python workers before filtering, packing, and rewriting to disk. We introduce metadata-only virtual Parquet row groups (`parquet_virtual.py`) so stock PyArrow decodes independent string pages concurrently while preserving document order and packing batch boundaries, eliminate redundant local BPE tokenizer reconstruction (`fast_tokenizer.py`) while retaining Transformers’ exact wrapper and `tokenizer_sha256`, stream all supported fast tokenizers through Hugging Face’s Rust `encode_batch_fast` (`hf_text.py`), and layer an exact C11 byte-level BPE encoder with inductive merge-tree shortcut certificates (`fast_text_ops.c`), native packing, and single-pass Arrow IPC writing (`packed_split.py`).

## Result

On `qwen3-4b-data-processing-cpu16` (16 pinned CPUs, CPU only, `Qwen/Qwen3-4B-Instruct-2507`, `HuggingFaceFW/fineweb-edu` `sample-10BT`, `seed: null`, 3 interleaved cold repeats + 1 discarded warm-up per side), whole-sample median throughput rose from **2,420.8 to 65,963.1 rows/s** (**27.248×**, `+2,624.8%`, `41.308 s → 1.516 s`), while process-tree CPU work dropped **59.7×** (`464.10 → 7.77 CPU-s`) and median launch-to-exit time fell from **68.2 to 28.6 s** (warm-up ratio **0.95**). All four official kit checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`), confirming identical training token IDs, sequence lengths, and row ordering.

- `whole sample`: `2,420.8` → `65,963.1 rows/s` (`27.248×`)

Supplementary official 16-CPU artifacts committed in `artifacts:` also pass all four checks on the same code: `qwen3-4b-tokenization-cpu16` (`21.208×`), `gemma4-26b-a4b-data-processing-cpu16` (`2.876×`, HF Rust fallback), and `gpt-oss-20b-data-processing-cpu16` (`2.404×`, HF Rust fallback).

## How to reproduce

From the checkout root inside the stock Halo 1.3.1 Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), run the following command. It uses 16 pinned CPUs (`gpus: 1` per CPU-row manifest rule, CPU only) and takes about 3 minutes from an empty cache including public downloads.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## What it builds on

Nothing beyond Halo’s existing stock dependencies (`datasets`, `pyarrow`, `tokenizers`, `transformers`, `trl`, `orjson`, and system `gcc`). All optimization code was written for this submission.

## Limits

Applies to supported raw-text datasets and standard Hugging Face fast-tokenizer wrappers (virtual Parquet row groups + HF Rust `encode_batch_fast` for supported fast tokenizers; native C11 byte-level BPE for compatible byte-BPE graphs). Virtual row groups decline nested, encrypted, or fully dictionary-coded chunks back to stock PyArrow `iter_batches`. Native packing and byte-BPE require GCC and writable executable scratch; missing GCC falls back cleanly (unpacked uses HF Rust Arrow; packed uses standard Halo), while compiler, load, or exhausted-noexec errors fail loud. Chat-template and multimodal paths use their existing implementations.

## Acknowledgment

- Rules read and accepted by: @a-qedaudit, 2026-12-10
