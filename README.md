# Lyra-326M

A 326M-parameter decoder-only Transformer trained from scratch on 6.4B tokens, on a single NVIDIA RTX 3060 Ti (8 GB VRAM), by a 14-year-old in Serbia.

This repository contains the complete pipeline: data streaming, pretraining, supervised fine-tuning (SFT), and the custom terminal chat interface.

**Model Weights:**
- Base Model: [luka0x12/Lyra-326M-base](https://huggingface.co/luka0x12/Lyra-326M-base)
- Instruct Model: [luka0x12/Lyra-326M-Instruct](https://huggingface.co/luka0x12/Lyra-326M-Instruct)

## The Build

- **Pretraining (PTL-1):** 195,312 steps on a mixture of FineWeb-Edu (70%), Cosmopedia v2 (20%), and Python-Edu (10%). Reached a validation loss of 2.32 nats (perplexity 10.19).
- **SFT (Second Voice):** ~78k examples using length-bucketed batches and assistant-only loss masking. Taught the base model to answer questions, refuse gracefully, and stop rambling.
- **Hardware:** One RTX 3060 Ti, 32 GB system RAM. Sustained ~10,000 tok/s during pretraining. Total wall-clock time: ~180 hours. Total energy: ~57 kWh.

## Repository Structure

```text
Lyra/
├── model.py              # Custom GPT architecture (RMSNorm, SwiGLU, QK-norm, residual scaling)
├── data.py               # Streaming pretraining data builder (crash-safe, zero-copy memmap)
├── train.py              # Pretraining loop with custom TUI dashboard and VRAM management
├── sft_data.py           # SFT corpus builder (normalizes schemas, applies loss masks)
├── instruct.py           # SFT training loop with bucketed batching
├── chat.py               # Ollama-style terminal chat interface with live context gauges
├── generate.py           # One-shot text continuation for the base model
├── pretrain_test.py      # 9-prompt sanity check for the base model
├── tools/
│   └── export_release.py # Strips optimizer states, dedupes tied weights, exports safetensors
├── docs/
│   ├── architecture.md   # Deep-dive technical writeup and failure ledger
│   ├── index.html        # Interactive documentation site
│   ├── style.css
│   └── main.js
└── data/
    └── sft/
        └── lyra_sft.jsonl # The custom 1,000-example persona/identity dataset
```

## Running Locally

You do not need to train this from scratch to use it. Download the instruct weights from Hugging Face and run the chat interface.

```bash
# Clone the repository
git clone https://huggingface.co/luka0x12/Lyra-326M-Instruct
cd Lyra-326M-Instruct

# Install dependencies
pip install torch sentencepiece safetensors numpy

# Start chatting
python chat.py
```

## Bigger GPUs (RTX 5090 / A100)

The training code is card-agnostic; only the launch configuration is not. On a
32 GB card the batch is the lever: micro-batch 32 with no accumulation, same
32,768 tokens per optimizer step, same learning rate.

```bash
./scripts/setup_env.sh            # venv + torch cu128 + preflight
./scripts/fetch_parquet.py --dest ../parquet   # optional: 43 GB of shards, aria2 -x8
PARQUET_DIR=../parquet ./scripts/build_data.sh # 6.4B tokens, ~30 min from local shards
./scripts/bench.sh                # sweep batch x checkpointing, print the fastest row
./scripts/train_5090.sh           # batch 32, accum 1, lr 6e-4
```

Streaming the Hub through hf-mirror moves 0.5-0.9 MB/s per stream, because every
read is an HTTP range request; the same parquet over `aria2c -x8 -s8` measured
26-75 MB/s on the same host. `--local-dir` reads the pre-fetched shards with
pyarrow at disk speed (~3.9M tokens/s with 16 tokenizer workers here), in the same
order and with byte-identical output, so a slow mirror stops being the bottleneck.

sm_120 (RTX 50) needs torch >= 2.7 on CUDA 12.8; `scripts/doctor.py` fails fast
with the install command when the wheel has no kernel for the card, instead of
dying at the first matmul. Full notes: [docs/5090.md](docs/5090.md).

## The Failure Ledger

Building a training pipeline from scratch on constrained hardware means hitting every edge case in PyTorch. The `docs/architecture.md` file contains a detailed ledger of the 9 major bugs encountered during this project, including:

1. **The 8x Loss Illusion:** The dashboard displayed a loss of 35.2 because the GPU accumulator summed micro-steps but the readout only divided by optimizer steps. The model was fine; the math in the UI was wrong.
2. **The Resume Rewind:** `best.pt` only saved when validation improved. Restarting with `--resume` loaded a checkpoint from 20,000 steps ago, silently throwing away 10 hours of compute. Fixed by introducing a separate `last.pt` progress tracker.
3. **CUDAGraph Collisions:** `torch.compile(mode="max-autotune")` enables CUDA graphs, which require static memory addresses. Combined with gradient accumulation and `set_to_none=True`, the backward pass allocated new gradient tensors inside the captured graph, causing instant OOM crashes.
4. **The "Drunk" Base Model:** At 1.5B tokens, the base model output pure semantic drift (e.g., claiming the capital of France was Luxembourg). This wasn't a bug; it was the expected intermediate state of a model that had learned syntax but not yet bound sparse factual entities.

## License

- **Code:** Apache-2.0. Use it, fork it, build your own.
- **Weights:** CC-BY-NC-4.0. The SFT mixture includes DailyDialog (CC BY-NC-SA 4.0) and non-commercial subsets of Tulu-3, so the final weights cannot be used for commercial products.
- **Custom SFT Data (`lyra_sft.jsonl`):** CC0 (Public Domain). Do whatever you want with the identity dataset.
