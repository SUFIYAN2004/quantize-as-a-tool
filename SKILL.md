---
name: quantize-as-a-tool
description: Use when you need a smaller open-weight LLM (up to 3B parameters) for a device or a budget and want the quality loss measured, not guessed. Plans from measured results, compresses a Hugging Face model with bitsandbytes (GPU) or GGUF (llama.cpp, CPU), returns a signed receipt, and downloads the file with its hash verified.
---

# Quantize-as-a-Tool

A service you call through the MCP tools below. You state a quality budget, it measures real formats against it, and it returns the smallest one that fits, with a signed receipt you can check.

## Use it when

- The user wants a smaller local version of an open model and has a memory limit and a quality tolerance.
- The user wants proof of what was done (format, measured loss, file hash), not just a file.

## Do not use it for

- Models above 3B parameters (2B for the GGUF engine). Gated models (Gemma, Llama) and models needing remote code are refused.
- Fine-tuning, or any claim about speed or task quality. Neither was measured (see below).
- Closed models.

## What it can and cannot promise (read this first)

- **Quality** is the perplexity increase on WikiText-2 against the fp16 model. It is a proxy. A small ARC-Easy check on two models agreed with it, but never promise "same accuracy for coding" or "for writing".
- **Size** means weight memory for bitsandbytes and file size for GGUF. Neither includes activations or the KV cache, so leave headroom (keeping about a quarter of memory free is a reasonable assumption, not a measured rule).
- **Coverage** is small. `plan_models` only knows models that were already measured. Anything else needs a job, which can take many minutes.
- **Speed** was not measured. Do not claim GGUF or any format is faster.
- A task preference such as "coding" or "writing" is a preference only. The service has no task benchmark, so do not rank models by it as if it were measured.

## Workflow

1. **Ask for** the memory available for weights (GB), whether there is an NVIDIA GPU, the quality tolerance, and an engine preference or none. Suggested budgets, as defaults and not promises: 5% careful, 10% balanced, 15% aggressive.
2. **Plan** with `plan_models(accuracy_budget_pct, max_size_gb, engines=["bitsandbytes","gguf"])`. It is instant. Read `signature_verified` and `key_source`. If the signature is false, stop. If the key is not pinned, say the check only detects tampering in transit.
3. **Choose** between `recommended` (lowest quality loss) and `smallest` (smallest file). They can come from different engines, so explain the trade. If nothing fits, read each `rejected` reason: `too_big`, `over_budget`, `not_measured`. Offer to raise the budget or the size limit. Do not invent an option.
4. **Compress** with `submit_quantize_job(model_id, accuracy_budget_pct, engine=...)`. Poll `get_quantize_job` every 10 to 30 seconds until `DONE` or `FAILED`. Use `engine="gguf"` only on a machine where llama.cpp is built.
5. **Verify** the result: `status` is `SUCCESS`, `signature_verified` is true, the loss is within the budget and the size within the limit.
6. **Download** with `download_artifact(artifact_id)`. Only trust the file if it returns `OK`. It checks the receipt's signature first and the weights' SHA-256 after.
7. **Report** what was done: format, measured loss, size, the hash, and the limits above.

## Rules

- Never skip the signature or the hash check, and never present an unsigned result as verified.
- `ENGINE_UNAVAILABLE` and `ENGINE_FAILED` are errors, not results. Say what failed.
- If a model is `REFUSED`, tell the user why. Do not look for a way around it.
- Never print the API key. Downloads go only to the configured download folder.
- If a measurement does not exist, say so instead of estimating it.

## Reading statuses

| Status | Meaning |
|---|---|
| `SUCCESS` | A format passed the budget. The result carries `artifact_id`, `artifact_sha256`, `winner`, `winner_stats` |
| `NO_CONFIG_MET_BUDGET` | No format stayed within the budget. Signed, but there is no artifact |
| `REFUSED` | Unsafe, gated, too large or unknown engine. `flags` explains |
| `ENGINE_UNAVAILABLE` / `ENGINE_FAILED` | GGUF engine problem. Not signed |
| `UNAUTHORIZED` / `NOT_FOUND` | Wrong API key, or an unknown or expired id |

## Tools

| Tool | Use |
|---|---|
| `plan_models` | Which measured models fit a size and quality limit. Instant |
| `submit_quantize_job` | Start a job. Optional `engine` |
| `get_quantize_job` | Poll a job. A finished result includes `signature_verified` |
| `quantize_model` | Synchronous. Only for models already measured |
| `download_artifact` | Download and verify a finished artifact |
| `service_health` | Reachability check |

## Setup

Set `QUANTIZE_URL` and `QUANTIZE_API_KEY`. Set `QUANTIZE_PUBLIC_KEY` to pin the signing key, which is recommended. Set `QUANTIZE_DOWNLOAD_DIR` to choose where downloads go. See the README for the rest.
