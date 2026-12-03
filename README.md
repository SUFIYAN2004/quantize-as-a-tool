# Quantize-as-a-Tool

**Model compression that AI agents can call, with an accuracy budget and proof.**

An agent sends a Hugging Face model ID and an accuracy budget. It gets back the smallest 4-bit or 8-bit version of that model that stays within the budget, together with measured size, measured quality change and a SHA-256 of the artifact. It is exposed over HTTP and as an MCP tool.

> **Category:** Software built for agents. Compression tools are built for ML engineers, with many formats, silent quality loss and no verification. This project gives agents one safe, bounded, verifiable call instead.

---

## Project status

A working prototype, tested end to end on a Colab T4 and by over 180 automated tests. It has been tried on six small models (up to 3B parameters) with bitsandbytes (NF4, int8), and has an optional GGUF engine (llama.cpp, CPU) with measurements for five models. The GGUF engine's logic is tested with fake `llama.cpp` tools, and it has had one real run through the service on Colab (Qwen2.5-0.5B at a 10% budget: `Q3_K_M`, 0.355 GB, +8.11%, from cached measurements, downloaded and hash-verified). The service has not yet measured a brand-new model through its GGUF engine on real `llama.cpp`. The five models were measured with the benchmark script instead. The container setup and the MCP server in a desktop client are untested. See [Known limitations](#known-limitations) and the roadmap below for what is not done.

## Why this exists

An agent that needs a smaller model (for an edge device, lower cost or faster inference) has no safe way to get one today. Calling a quantizer blindly can ship a degraded model without anyone noticing, and the right format differs from model to model.

This service makes the trade-off explicit:

- The caller states how much quality it can lose (`accuracy_budget_pct`).
- The service **measures** each candidate format against the fp16 baseline instead of assuming.
- The caller receives the smallest format that passes, or a clear refusal.

## Measured results

Tesla T4, WikiText-2 perplexity (40k tokens, 512-token windows), 10% budget unless noted.

| Model | Params | Format chosen | Size (vs fp16) | Perplexity change |
|---|---|---|---|---|
| Qwen2.5-0.5B | 0.5B | int8 | 0.63 GB (vs 0.99 GB) | +0.89% |
| TinyLlama-1.1B-Chat | 1.1B | NF4 4-bit | 0.75 GB (vs 2.2 GB) | +5.42% |
| Qwen2.5-1.5B | 1.5B | NF4 4-bit | 1.12 GB (vs ~3.1 GB) | +8.66% |
| Phi-2 | 2.7B | NF4 4-bit | 1.78 GB (vs ~5.6 GB) | +5.94% |
| SmolLM2-1.7B | 1.7B | int8 | 1.81 GB (vs 3.42 GB) | +2.64% |
| OLMo-1B | 1.2B | NF4 4-bit | 0.95 GB (vs ~2.4 GB) | +7.21% |

**Key finding:** the right format depends on the model. On Qwen2.5-0.5B, 4-bit costs +12.9% perplexity and fails a 10% budget, so the service falls back to int8. With a 15% budget the same model accepts 4-bit at about 0.47 GB. On TinyLlama, Qwen2.5-1.5B, Phi-2 and OLMo-1B, 4-bit passes on the first try. SmolLM2-1.7B is a counter-example: 4-bit costs +15.3%, so the service falls back to int8 even though the model is larger than Qwen2.5-0.5B. Within the Qwen family, the 4-bit penalty shrinks as the model grows (+12.9% at 0.5B, +8.7% at 1.5B). Model size alone does not predict which format wins, so a fixed rule such as "use 4-bit above 1B parameters" would have shipped SmolLM2 with a 15% quality loss. Measuring against the budget avoids that. For SmolLM2, a 20% budget would accept 4-bit at about 1.0 GB.

Raw reports are in [`results/`](results/), and every measured configuration is cached in [`memory.json`](memory.json).

## How it works

```mermaid
flowchart LR
    A[Calling agent] -->|model_id, budget| B[Fetcher]
    B -->|safe + feasible| C[Quantizer]
    B -->|refused + flags| A
    C -->|candidates, smallest first| D{Meets budget?}
    D -->|no| C
    D -->|yes| E[Validator]
    M[(memory.json)] <--> C
    E -->|artifact, size, ppl change, SHA-256| A
```

1. **Fetcher** reads metadata only, with no weight download and no code execution. It refuses gated, pickle-only, remote-code (`trust_remote_code`), already-quantized and oversized (>3B parameters) models, and returns the reasons as machine-readable flags.
2. **Quantizer** walks a ladder of formats (NF4 + double quantization, NF4, int8), smallest first. It stops at the first one whose perplexity increase over the fp16 baseline is within the budget.
3. **Validator** records the perplexity change, the size and a SHA-256 of the saved weights so the result can be checked later.
4. **Memory** stores every measured configuration per model. Known failures are skipped and known passes are not re-measured, so repeat requests return in seconds.

## Agent-facing features

| Feature | Behavior |
|---|---|
| Explicit budget | `accuracy_budget_pct` is an input, not a hidden default |
| Clean refusals | Bad input returns `200` with `status: REFUSED` and `flags`, never a crash |
| Auth | `/quantize` requires an `X-API-Key` header |
| GPU lock | Concurrent requests queue instead of fighting over VRAM |
| Size cap | Models above 3B parameters are refused before any download |
| Plan before you spend | `POST /plan` answers "which known models fit my size and quality limits?" from the cache, with no GPU, so an agent can decide before it asks for a job |
| Two engines | `bitsandbytes` (GPU) is the default. `"engine": "gguf"` uses llama.cpp (CPU) and returns a single `.gguf` file. On the models measured so far it gives smaller files at a similar or lower quality loss |
| Async jobs | `POST /jobs` returns a job ID instantly and `GET /jobs/{id}` reports progress, so long runs never hit a tunnel timeout |
| Per-request output | Each request writes to its own artifact folder |
| Artifact download | `GET /artifacts/{artifact_id}` returns the finished model as a zip. The `artifact_id` is inside the signed receipt, and a client can check the downloaded weights against the receipt's SHA-256 |
| Verification | Result includes size, perplexity change and artifact SHA-256 |
| Signed reports | Every `SUCCESS` or `NO_CONFIG_MET_BUDGET` result is signed with Ed25519, and the public key is served at `GET /public-key` |

## Demo: an agent picks a model for a 1 GB device

[`demo_agent.py`](demo_agent.py) is a small agent with a concrete task: *deploy a chat model to a device with 1 GB for weights, accepting at most 8% perplexity loss.* It uses only the service's HTTP API:

1. `POST /plan` asks which already-measured models fit both limits (cheap, no GPU).
2. It verifies the plan's signature before trusting it.
3. It submits the best candidate as a job and polls it.
4. It checks the signed receipt (status, signature, model, quality loss, size, artifact hash) before deciding.
5. It confirms that an edited receipt fails verification.
6. It downloads the artifact (`GET /artifacts/{id}`) and checks the weights against the signed SHA-256.
7. It changes one byte of the downloaded weights to show the check catches it, then restores it.

With the measurements in this repository, at an 8% budget and a 1 GB limit, three models fit (Qwen2.5-0.5B as int8, TinyLlama-1.1B and OLMo-1B as 4-bit), Phi-2 and SmolLM2-1.7B are rejected as too big, and Qwen2.5-1.5B is rejected as over budget. The agent picks Qwen2.5-0.5B int8 (+0.89%, 0.63 GB), because it has the lowest quality loss.

```bash
BUDGET_PCT=8 MAX_SIZE_GB=1.0 QUANTIZE_URL=http://127.0.0.1:8000 \
QUANTIZE_API_KEY=$KEY python demo_agent.py
```

The same pattern, an explicit limit, a measured result and a signed receipt the agent checks before acting, applies to other agent actions. Quantization is the first example. In the demo the agent trusts the key the service advertises. A real agent would pin the public key in advance (`TRUSTED_PUBLIC_KEY`).

## Quick start (Google Colab, T4 GPU)

Set the runtime to **T4 GPU** and run this in a **fresh** runtime, before importing anything else. Installing packages after `transformers` is already loaded can break the session.

```python
!git clone https://github.com/SUFIYAN2004/quantize-as-a-tool
%cd quantize-as-a-tool
!pip install -q -r requirements.txt
%run quantize_service.py
server, key, url = start_service()
print(url)  # the API key is saved to /content/api_key.txt
```

`start_service()` starts the API on port 8000 and opens a temporary public URL through a Cloudflare quick tunnel.

## API

### `POST /quantize`

Header: `X-API-Key: <key>`

```json
{
  "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "accuracy_budget_pct": 10.0,
  "bits": "auto",
  "engine": "bitsandbytes"
}
```

`bits` applies to the bitsandbytes engine only. `engine` is `"bitsandbytes"` (default) or `"gguf"`; see [GGUF engine](#gguf-engine-second-mode).

`bits` is `"auto"`, `"4"` or `"8"`.

```bash
curl -X POST "$URL/quantize" \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "accuracy_budget_pct": 10}'
```

**Success**

```json
{
  "status": "SUCCESS",
  "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "winner": "nf4+double_quant",
  "winner_stats": { "ppl_increase_pct": 5.42, "size_gb": 0.747 },
  "fp16_size_gb": 2.2,
  "attempts": [
    { "config": "nf4+double_quant", "ppl_increase_pct": 5.42, "size_gb": 0.747,
      "source": "memory", "verdict": "PASS" }
  ],
  "artifact_id": "TinyLlama_TinyLlama-1.1B-Chat-v1.0_10.0",
  "artifact_sha256": "…",
  "signed_at": "…", "signature": { "…": "…" }
}
```

**Refusal**

```json
{ "status": "REFUSED", "flags": ["TOO_LARGE: 7615.6M params > 3000M limit"] }
```

Possible flags: `GATED`, `NOT_FOUND`, `TOO_LARGE`, `TOO_LARGE_FOR_GGUF`, `REMOTE_CODE`, `PICKLE_ONLY`, `ALREADY_QUANTIZED`, `UNKNOWN_ENGINE`, `FETCH_ERROR`.

Other statuses: `NO_CONFIG_MET_BUDGET` (no format stayed within the budget), `UNAUTHORIZED` (HTTP 401, missing or wrong key), and for the GGUF engine `ENGINE_UNAVAILABLE` (llama.cpp is not built here) and `ENGINE_FAILED` (conversion, quantization or measurement failed). Those two are not signed.

### `POST /jobs` and `GET /jobs/{job_id}` (recommended for new models)

`POST /jobs` takes the same body as `/quantize` and returns immediately:

```json
{ "job_id": "c1cd88e92203", "status": "QUEUED" }
```

Poll `GET /jobs/{job_id}` (same `X-API-Key` header) every 10 to 30 seconds. `status` moves through `QUEUED`, `RUNNING`, then `DONE` or `FAILED`. When `DONE`, the response includes `result`, which has the same shape as the `/quantize` response (a `SUCCESS` result or a `REFUSED` one with flags). An unknown job ID returns `404`.

### `POST /plan`

Header: `X-API-Key: <key>`. Reads only the measurement cache, so it returns instantly and needs no GPU.

```json
{ "accuracy_budget_pct": 8.0, "max_size_gb": 1.0, "model_ids": ["optional", "subset"] }
```

Returns `status: "PLAN"` (signed like other reports) with `recommended`, `fits` (best quality first) and `rejected`, each rejection having a `reason` of `too_big`, `over_budget` or `not_measured`. For each model it names the config a job with the same budget would deliver. Sizes are weight memory footprints and exclude activations and the KV cache, so leave headroom on a real device. A plan covers only models that have been measured, so an `over_budget` result with unmeasured formats listed may still be satisfiable by a job.

### `GET /artifacts/{artifact_id}`

Header: `X-API-Key: <key>`. Downloads a finished artifact as an uncompressed zip containing the folder's files (weights, `config.json`, tokenizer files). Use the `artifact_id` from a signed `SUCCESS` result. IDs are limited to letters, digits, `.`, `_` and `-`, and only folders directly inside the artifact root are served; anything else returns `404`.

[`agent_client.py`](agent_client.py) does the safe version for a client: it checks the receipt's signature **before** downloading, refuses archives with nested or unsafe paths, caps the size, and compares the extracted weights with the receipt's `artifact_sha256`. On any mismatch it deletes what it extracted.

```python
from agent_client import download_artifact

out = download_artifact(URL, KEY, receipt, trusted_public_key, "downloads")
# {"status": "OK", "path": "downloads/<artifact_id>", ...}  or  {"status": "FAILED", "reason": "..."}
```

`verify_report.verify_artifact_folder(folder, receipt, trusted_key)` is the underlying check. **The hash covers the weight files only** (`*.safetensors`). It does not cover `config.json` or the tokenizer files, so those are not integrity-protected by the receipt.

### `GET /public-key`

Returns `{"alg": "ed25519", "public_key": "<base64>"}`. No API key required.

### `GET /health`

Returns `{"ok": true}`. No key required.

## Task benchmark check (ARC-Easy)

Perplexity is a proxy, so we spot-checked whether the budget tracks real task accuracy. Multiple-choice accuracy on the first 400 ARC-Easy test questions, scored by length-normalised log-likelihood of each answer (a small custom scorer, not `lm-eval`). Raw numbers: [`results/benchmarks_arc.json`](results/benchmarks_arc.json).

| Model | Format | Perplexity change | ARC-Easy accuracy |
|---|---|---|---|
| Qwen2.5-0.5B | fp16 | baseline | 59.2% |
| Qwen2.5-0.5B | NF4 4-bit | +12.9% (fails 10% budget) | 56.2% (-3.0) |
| Qwen2.5-0.5B | int8 | +0.9% (passes) | 59.2% (0.0) |
| TinyLlama-1.1B | fp16 | baseline | 55.2% |
| TinyLlama-1.1B | NF4 4-bit | +5.4% (passes) | 54.8% (-0.4) |

The formats that passed the perplexity budget showed no measurable accuracy change, and the one that failed showed the only visible drop. This is consistent with the budget doing its job, but it is not conclusive: with 400 questions each figure carries roughly +/-2.5 points of noise, only two models were checked, and the scorer is not comparable with published leaderboard numbers. A looser budget is a real trade: accepting Qwen2.5-0.5B 4-bit at 15% costs about 3 points of accuracy here.

## GGUF experiment (Qwen2.5-0.5B)

To see whether another quantization method beats our bitsandbytes formats, we built `llama.cpp` on CPU, converted Qwen2.5-0.5B to an fp16 GGUF, quantized it to several GGUF types and measured WikiText-2 perplexity with `llama-perplexity` (512-token context, 24 chunks, about 12,000 tokens). Every type is compared with the fp16 GGUF from the same tool. Script: [`experiments/gguf_benchmark.py`](experiments/gguf_benchmark.py). Raw numbers: [`results/gguf_qwen2.5-0.5b.json`](results/gguf_qwen2.5-0.5b.json).

| GGUF type | File size | Perplexity | Change vs fp16 GGUF |
|---|---|---|---|
| f16 | 994 MB | 13.2557 | baseline |
| Q8_0 | 531 MB | 13.2875 | +0.24% |
| Q5_K_M | 420 MB | 13.4888 | +1.76% |
| Q4_K_M | 398 MB | 13.651 | +2.98% |
| Q4_0 | 352 MB | 14.7683 | +11.41% |
| Q3_K_M | 355 MB | 14.3301 | +8.11% |

For comparison, the same model with bitsandbytes in this project (a different evaluation setup): NF4 at 0.45 GB with +12.9%, and int8 at 0.63 GB with +0.9%.

**What it shows.** Q4_K_M is smaller than our NF4 and costs about a quarter of its quality loss. Q8_0 is smaller than our int8 and loses less. The plain 4-bit type (Q4_0, +11.4%) lands close to NF4 (+12.9%), which suggests the two setups are comparable in spirit and that the difference comes from the K-quant method. Q3_K_M beats Q4_0 at the same size. This would fill the gap where our ladder jumps from a failing 4-bit to int8.

**What it does not show.**

- One model, and about 12,000 tokens, so differences under roughly 1% are noise.
- The percentages are against each tool's own fp16 baseline and the setups differ, so only the direction is comparable with our other results.
- GGUF also quantizes the embedding table, which bitsandbytes leaves in fp16, so part of the size gap is not better rounding.
- The Colab build was CPU-only, so this experiment measured no speed. Speed was measured later on a laptop (see below).
- GGUF is available in the service as an optional second engine, described in the next section.

## GGUF on more models (laptop run)

The benchmark script (`experiments/gguf_benchmark.py`) measured four more models on a laptop (HP Victus, Ryzen 5 5000 series, 16 GB RAM, Radeon RX 5600M used through Vulkan) with llama.cpp release b12870. Same method as above: each type against the fp16 GGUF from the same tool, perplexity on the CPU, 24 chunks of 512 tokens. Raw numbers are in `results/gguf_*.json`.

**File size and perplexity change** (Qwen2.5-0.5B is the Colab run; the laptop run of it differed by about 0.2 points or less):

| Model | f16 | Q3_K_M | Q4_K_M | Q5_K_M | Q8_0 |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B | 994 MB | 355 MB, +8.11% | 398 MB, +2.98% | 420 MB, +1.76% | 531 MB, +0.24% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 2201 MB | 548 MB, +4.82% | 668 MB, +1.05% | 782 MB, +0.92% | 1170 MB, -0.25% |
| Qwen/Qwen2.5-1.5B | 3094 MB | 824 MB, +18.40% | 986 MB, +3.17% | 1125 MB, +0.57% | 1647 MB, -0.17% |
| HuggingFaceTB/SmolLM2-1.7B | 3425 MB | 860 MB, +23.49% | 1056 MB, +7.00% | 1225 MB, +1.73% | 1820 MB, -0.04% |
| Qwen/Qwen2.5-Coder-1.5B | 3094 MB | 824 MB, +14.75% | 986 MB, +2.93% | 1125 MB, +0.81% | 1647 MB, -0.14% |

Small negative changes on Q8_0 are noise: the measurement wobbles by roughly 0.3 points, so differences below that mean nothing. `Q3_K_M` is too lossy on the larger models, so at a 10% budget the ladder moves up to `Q4_K_M` there.

**What each engine picks at a 10% quality budget** (bitsandbytes sizes are memory footprints, GGUF sizes are file sizes, and the two setups are not identical, so compare the direction only):

| Model | bitsandbytes | GGUF |
|---|---|---|
| Qwen/Qwen2.5-0.5B | int8 0.63 GB (+0.89%) | Q3_K_M 0.355 GB (+8.11%) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | NF4 0.747 GB (+5.42%) | Q3_K_M 0.548 GB (+4.82%) |
| Qwen/Qwen2.5-1.5B | NF4 1.122 GB (+8.66%) | Q4_K_M 0.986 GB (+3.17%) |
| HuggingFaceTB/SmolLM2-1.7B | int8 1.812 GB (+2.64%) | Q4_K_M 1.056 GB (+7.00%) |
| Qwen/Qwen2.5-Coder-1.5B | n/a | Q4_K_M 0.986 GB (+2.93%) |
| allenai/OLMo-1B-hf | NF4 0.949 GB (+7.21%) | n/a |
| microsoft/phi-2 | NF4 1.784 GB (+5.94%) | n/a |

`n/a` means no measurement: Coder-1.5B was only measured with GGUF, OLMo-1B failed in the GGUF run, and Phi-2 is above the GGUF engine's 2B cap.

**Generation speed on that laptop** (tokens per second from `llama-bench`, 2 repetitions, 128 generated tokens; "CPU" is `-ngl 0` and "GPU" is `-ngl 99` through Vulkan):

| Model | f16 CPU | Q4_K_M CPU | f16 GPU | Q4_K_M GPU |
|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B | 38.33 | 62.9 | 97.16 | 161.86 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 18.57 | 49.51 | 54.23 | 134.58 |
| Qwen/Qwen2.5-1.5B | 12.98 | 34.42 | 35.83 | 93.7 |
| HuggingFaceTB/SmolLM2-1.7B | 11.58 | 31.75 | 33.98 | 88.66 |
| Qwen/Qwen2.5-Coder-1.5B | 12.8 | 34.44 | 35.82 | 93.61 |

Quantized files generated roughly 1.7 to 2.7 times faster than the fp16 GGUF on this machine. This is one laptop, one short benchmark, and no comparison with bitsandbytes. A GPU-backend build can still use the GPU for prompt processing at `-ngl 0`, so treat the CPU column as indicative.

## GGUF engine (second mode)

Besides bitsandbytes, the service can quantize with `llama.cpp` and return a GGUF file. Ask for it with `"engine": "gguf"` on `POST /quantize` or `POST /jobs`. The rule is the same: the caller gives an accuracy budget, the engine walks a ladder from the smallest type up (`Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q8_0`), measures each against the fp16 GGUF produced by the same tool, and returns the first one within budget, or `NO_CONFIG_MET_BUDGET`.

| | bitsandbytes (default) | GGUF |
|---|---|---|
| Runs on | GPU | CPU (llama.cpp) |
| Ladder | NF4 + double quant, NF4, int8 | Q3_K_M, Q4_K_M, Q5_K_M, Q8_0 |
| Size cap | 3B parameters | 2B parameters (`GGUF_MAX_PARAMS_M`) |
| Artifact | folder: safetensors, config, tokenizer | one `.gguf` file (tokenizer inside) |
| Size reported | weights memory footprint | file size |
| Cached in `memory.json` | top level (`configs`) | under its own `gguf` key |
| Receipt field `engine` | `bitsandbytes` | `gguf` |

The receipt's `artifact_sha256` covers `*.safetensors` and `*.gguf` files, and `hash_scope` says so. Older receipts verify as before.

**Measured so far:** five models, in `memory.json` (Qwen2.5-0.5B from the Colab experiment above, four more from a laptop run, described below). On Qwen2.5-0.5B at a 10% budget the GGUF engine delivers `Q3_K_M` at 0.355 GB (+8.11%), where bitsandbytes needs int8 at 0.63 GB. At 8% it delivers `Q4_K_M` at 0.398 GB. `POST /plan` with `"engines": ["bitsandbytes", "gguf"]` shows both side by side. `recommended` is the lowest quality loss and `smallest` is the smallest file, and they can come from different engines.

**Setup (Colab, CPU build, roughly 5 to 10 minutes).** Use absolute paths, and do not run `llama.cpp`'s own `pip install -r`, which can replace your PyTorch.

```bash
%%bash
cd /content
git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /tmp/cmake.log 2>&1
cmake --build build -j 2 --target llama-quantize llama-perplexity > /tmp/build.log 2>&1
ls build/bin | grep -E "llama-(quantize|perplexity)"
```

| Environment variable | Default | Meaning |
|---|---|---|
| `LLAMA_CPP_DIR` | `/content/llama.cpp` | where llama.cpp is built |
| `GGUF_WORK_DIR` | `/content/gguf_work` | keeps one fp16 GGUF per model, which can be large |
| `GGUF_THREADS` | CPU count | threads for `llama-perplexity` |
| `GGUF_CHUNKS` | `24` | perplexity sample size (about 12,000 tokens at context 512) |
| `GGUF_MAX_PARAMS_M` | `2000` | size cap for this engine, in millions of parameters |
| `LLAMA_CPP_BIN` | `<LLAMA_CPP_DIR>/build/bin` | folder with the tools. A Windows release zip is one flat folder of `.exe` files |
| `LLAMA_CPP_CONVERT` | `<LLAMA_CPP_DIR>/convert_hf_to_gguf.py` | path to the converter script |

**Measuring more models on your own machine.** [`experiments/gguf_benchmark.py`](experiments/gguf_benchmark.py) measures several models in one go and saves after every step, so an interrupted run resumes. It also measures speed with `llama-bench` on the CPU and, with a GPU build, on the GPU. A Windows release zip of llama.cpp works (for example the Vulkan build), and you also need `convert_hf_to_gguf.py` from the llama.cpp source and Python with torch, transformers, datasets and huggingface_hub. Perplexity always runs with `-ngl 0` so numbers stay comparable between machines. Speed numbers belong to that machine only, and a GPU-backend build may still use the GPU for prompt processing even at `-ngl 0`.

```
python experiments\gguf_benchmark.py --bin-dir "C:\llama" --convert-script "C:\llama.cpp\convert_hf_to_gguf.py" --work "D:\gguf_work" --hardware "describe your laptop"
python experiments\merge_gguf_results.py --results-dir results --memory memory.json
```

The second command folds the results into `memory.json` under each model's `gguf` key, and leaves a model alone if it already has GGUF data (add `--force` to replace it).

**Cautions**

- The first request for a new model downloads it, converts it to fp16 GGUF and measures each type on the CPU. That takes minutes at least and was not timed on large models, so use `POST /jobs`.
- It shares the service's single lock with the GPU engine, so only one heavy job runs at a time.
- `llama.cpp` is not in the Docker image. Build or mount it and set `LLAMA_CPP_DIR`.
- Speed was measured on one laptop only (see below), not through the service and not against bitsandbytes.
- Part of GGUF's size advantage comes from quantizing the embedding table, which bitsandbytes leaves in fp16, so the sizes are not a pure comparison of rounding methods.

## Frontend (Streamlit)

[`app.py`](app.py) is a small page for people who would rather answer questions than call an API. You give a model (or type a Hugging Face ID), your RAM, your graphics card and its memory, what you will use it for, and how much quality you can give up. It answers from `memory.json`:

- how much memory it assumes for the weights (about 70% of graphics memory when there is a GPU, otherwise about 35% of RAM, or a number you set) and which format families your machine can use (bitsandbytes needs an NVIDIA card, GGUF runs anywhere)
- whether your model fits, in plain words, and if not why (too big, over the quality budget, only measured with a format your machine cannot use, or not measured at all), plus measured models that do fit
- every measured format of your model with the reason each one does or does not fit
- a "Compress it" panel that asks a running service to do the work, checks the signed receipt, downloads the file and checks its hash

```
pip install streamlit requests cryptography
streamlit run app.py
```

The logic lives in [`advisor.py`](advisor.py) and is tested against the real measurements. Honest limits: there is no AI agent in it, only rules over measured data. The memory rules are assumptions. A coding preference only points to a model by its name (no coding benchmark exists here). It can only advise about models that were measured. "Compress it" needs a running service, such as the Colab one or a machine with the tools, and it fetches the signing key from that service, so it detects tampering in transit but does not prove who runs the service. The tests run `app.py` against a stand-in for Streamlit, not in a browser.

## Signed validation reports

Each `SUCCESS` and `NO_CONFIG_MET_BUDGET` result carries a `signed_at` timestamp and a `signature` block:

```json
"signed_at": "2026-11-24T06:00:13+00:00",
"signature": { "alg": "ed25519", "public_key": "<base64>", "value": "<base64>" }
```

The signature covers the whole report in canonical JSON (sorted keys, no whitespace), so changing any field invalidates it. A calling agent can check a report without trusting the transport:

```python
import requests
from verify_report import verify_report

pub = requests.get(f"{URL}/public-key").json()["public_key"]
ok = verify_report(report, pub)   # True only if unmodified and signed by this key
```

[`results/signed_report_tinyllama.json`](results/signed_report_tinyllama.json) is a real signed report you can verify offline. Run `verify_report(report, report["signature"]["public_key"])` to check it.

**What a signature proves, and what it does not**
- It proves the report was not changed after signing and was signed by the holder of the private key.
- It does not prove the measurements are correct. It vouches for what the service reported, not for the quality of the evaluation.
- `verify_report` takes the trusted public key as an argument and does not trust the key embedded in the report, because an attacker could sign a forged report with their own key. Verifying against the report's own key only proves it was not edited.
- The canonical form follows Python's `json.dumps(sort_keys=True, separators=(",", ":"))`. A verifier or proxy in another language that re-serialises `10.0` as `10` will make a valid signature fail, so verify the report exactly as received or reproduce Python's formatting.
- In the Colab setup the signing key is generated fresh each session (`/content/signing_key.pem`), so the key you trust changes every time. A real deployment would keep a fixed key and publish its public half somewhere verifiers already trust. Never commit the private key (`*.pem` is in `.gitignore`).

## Use it as an MCP tool

[`mcp_server.py`](mcp_server.py) is a small MCP server that forwards tool calls to the running service. It exposes six tools:

| Tool | Use |
|---|---|
| `plan_models` | Which measured models fit a size and quality limit. Instant, no GPU. Reports whether the plan's signature verified. Pass `engines` to compare bitsandbytes and GGUF. |
| `submit_quantize_job` / `get_quantize_job` | Start a job (optionally `engine="gguf"`) and poll it. A finished result includes `signature_verified`. |
| `quantize_model` | Synchronous, for models already measured |
| `download_artifact` | Download a finished artifact into the local download folder and verify it. Only works for an `artifact_id` from a result fetched in this session. |
| `service_health` | Reachability check |

The agent cannot choose where files go: downloads land in `QUANTIZE_DOWNLOAD_DIR` under the receipt's own `artifact_id`. For independent trust, pin the service's key with `QUANTIZE_PUBLIC_KEY`. Without it the server asks the service for its key, which detects tampering in transit but not a dishonest service, and every result says which it used (`key_source`).

Run it on your own machine, since MCP clients such as Claude Desktop launch local processes:

```bash
pip install "mcp[cli]<2" requests cryptography
export QUANTIZE_URL=https://YOUR-TUNNEL.trycloudflare.com
export QUANTIZE_API_KEY=YOUR_KEY
export QUANTIZE_PUBLIC_KEY=THE_BASE64_KEY_FROM_GET_/public-key   # recommended
python mcp_server.py
```

Claude Desktop configuration:

```json
{
  "mcpServers": {
    "quantize": {
      "command": "python",
      "args": ["/full/path/to/mcp_server.py"],
      "env": {
        "QUANTIZE_URL": "https://YOUR-TUNNEL.trycloudflare.com",
        "QUANTIZE_API_KEY": "YOUR_KEY",
        "QUANTIZE_PUBLIC_KEY": "THE_BASE64_KEY"
      }
    }
  }
}
```

Pin `mcp<2`. Version 2 renamed `FastMCP`, and this code targets 1.x. The URL and key change every time the Colab service restarts.

## Run it outside Colab (Docker)

A `Dockerfile`, `docker-compose.yml` and `serve.py` run the same service as a container with a fixed API key (`API_KEY` environment variable), a persistent signing key and a persistent measurement cache. Requires a machine with an NVIDIA GPU and the NVIDIA Container Toolkit.

```bash
echo "API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" > .env
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

See [`DEPLOY.md`](DEPLOY.md) for configuration, safe public access (stable tunnel or reverse proxy), what persists, and troubleshooting. **Status:** the container files have been written and syntax-checked but not yet built on a GPU machine.

## Tests

The suite needs no GPU, no network and no model downloads. The heavy libraries are mocked, and the tests use a temporary signing key and measurement cache, so they never touch your real ones.

```bash
pip install -r requirements-dev.txt
python -m pytest -q        # or: python -m unittest discover -s tests -t .
```

What is covered:
- **Planner:** which models fit, rejection reasons, inclusive boundaries, sort order, and that it never modifies the cache.
- **Quantizer logic** (with fake models): fallback from 4-bit to int8, stopping at the first passing format, `NO_CONFIG_MET_BUDGET`, the `bits` option, measurement reuse, and that the planner and quantizer always agree on the chosen format.
- **Signing:** valid reports verify; edits, moved signatures, malformed signatures and reports signed by another key are all rejected.
- **API-key gate:** every protected route needs the key and every public route stays open.
- **Fetcher:** remote code, pickle-only, already-quantized, gated and oversized models are refused, and fetch errors become clean refusals.
- **Endpoints and jobs:** refusals, signed results, per-request folders, job success and failure, unknown job IDs.
- **Artifact download** (`tests/test_artifacts.py`, `tests/test_agent_tools.py`): the signed `artifact_id`, the zip contents, rejection of traversal, odd ids and symlinks, safe extraction, and a client that checks the signature before downloading and rejects corrupted weights, evil archives, wrong keys, missing artifacts and oversize downloads. Runs against a small fake service with a real signing key.
- **MCP tools** (against the same fake service, with a stand-in for the `mcp` package): `plan_models`, receipt verification, download end to end, and that the agent cannot pick the destination.
- **The demo agent** (`demo_agent.py`) end to end, including stopping on a tampered receipt or a corrupted download.
- **Frontend** (`tests/test_frontend.py`): the memory and engine rules, every verdict (fits, too big, over budget, wrong format family, not measured), that no suggestion ever breaks the limits, the compress flow against a fake service (signature checked before download, corrupted and tampered cases), and `app.py` run end to end against a stand-in for Streamlit.
- **GGUF engine** (`tests/test_gguf_engine.py`, `tests/test_gguf_service.py`): the ladder logic and caching with fake tools, the `llama.cpp` wrapper with a fake runner (commands, working folders, failed or empty outputs, cached conversion), routing and the size cap in the service, unsigned engine errors, the plan across both engines, and that the hash and the Dockerfile cover the new files. These use fakes. They do not run `llama.cpp`.
- **Repository checks** (`tests/test_repo.py`): the README's results table and the demo claim match `memory.json`, README links and Dockerfile `COPY` targets exist, `.dockerignore` and `*.pem` in `.gitignore` are present, no secrets or private keys are committed, notebooks carry no widget state, `serve.py` refuses a missing or short API key, and the signature verifier returns `False` (never raises) on malformed input.
- **HTTP wiring** (`tests/test_http.py`): the same routes through FastAPI. These tests skip themselves when `fastapi` and `httpx` are not installed.

These tests check the decision logic, not real quantization quality. Running actual models on a GPU is covered by the measured results above, not by the test suite.

## Repository layout

```
quantize_service.py        Fetcher, quantizer, validator, memory, signing and API server
verify_report.py           Standalone verifier for signed reports and downloaded artifacts
agent_client.py            Safe, verified artifact download and plan helpers for agents
tests/, requirements-dev.txt   Automated tests (no GPU needed), see Tests above
budget_planner.py          Cache-based planner behind POST /plan, covers both engines (pure Python)
gguf_engine.py             GGUF engine: llama.cpp convert, quantize and measure (second mode)
app.py, advisor.py         Streamlit frontend and the tested advice logic behind it
experiments/               GGUF benchmark (multi-model, speed, resumable) and the merge into memory.json
SKILL.md                   Instructions for an agent that uses the service (when, how, and what not to claim)
tests/                     Test suite (no GPU or network needed)
requirements-dev.txt       Dependencies for running the tests
demo_agent.py              Example agent: plan, request, verify receipt, decide
serve.py                   Production entrypoint (env-var API key, no Colab)
Dockerfile, docker-compose.yml, .dockerignore   Container setup (see DEPLOY.md)
DEPLOY.md                  Deployment and operations notes
mcp_server.py              MCP wrapper around the HTTP service
memory.json                Measured results per model (the cache)
requirements.txt           Python dependencies
results/                   Raw JSON reports from the runs above
quantize_as_a_tool.ipynb   Development notebook (build log)
```

## Security notes

- Model files are read as safetensors. Pickle-only repos and `trust_remote_code` models are refused, since loading them means running untrusted content.
- The fetcher checks metadata first, so oversized or gated requests cost almost nothing.
- The tunnel URL is public. The API key is generated at startup, stored only in `/content/api_key.txt` and excluded by `.gitignore`. Never commit it.
- Quick tunnels have no rate limiting. Keep the URL private, and stop the runtime when you are done.

## Known limitations

- **Tunnel timeout (mitigated).** Cloudflare quick tunnels drop requests running longer than about 100 seconds. Use `POST /jobs` and poll for any model that is not yet in `memory.json`. The synchronous `/quantize` endpoint is only safe for models already measured. Jobs are held in memory, so a service restart forgets job IDs, although measured results persist in `memory.json`.
- **Perplexity is a proxy.** A small ARC-Easy check (see above) agrees with it in direction, but covers two models only. It is reliable for comparing formats of the same model, but the absolute values are not comparable with published WikiText-2 numbers because of the shortened evaluation. Task-level benchmarks are the next step.
- **Gated models untested.** The fetcher refuses gated repos by default. Running Gemma or Llama requires accepting the license (and sometimes waiting for manual approval) on the Hugging Face account, plus a read token stored as a secret, never in code or in the repository.
- **Artifact downloads are basic.** The hash covers the weights only, not `config.json` or the tokenizer files. Artifacts stay on the service's disk until you delete them (there is no cleanup), and a download builds a temporary zip of the same size, so leave free disk. Re-running the same model and budget replaces its folder, so a download at that moment can fail the hash check. Through a free Cloudflare quick tunnel a multi-gigabyte download can be slow. Gemma and Llama licenses apply to compressed copies too.
- **Small sample.** Six models, all at or below 3B parameters, on one T4.
- **Speed was measured on one laptop only.** The bitsandbytes formats (NF4, int8) reduce memory but do not speed up generation. Quantized GGUF files generated about 2 to 3 times faster than fp16 GGUF on that laptop (see the GGUF laptop run), but that is one machine and one short benchmark, and it was not compared with bitsandbytes. GPTQ and AWQ were not tried.
- **The GGUF engine is new.** Five models up to 1.7B parameters have GGUF measurements (CPU, 24 chunks, a small sample). OLMo-1B failed at the fp16 baseline step on llama.cpp release b12870 (cause not investigated), so it has none. The first request for a new model is slow, and its sizes are file sizes, not directly comparable with bitsandbytes' memory footprint.
- **Size accounting.** The Qwen 4-bit figure (about 0.47 GB) was measured with a different method from the other rows. The like-for-like figure from the same method as the rest is 0.45 GB for plain NF4.
- **Colab is temporary.** The URL, key, downloaded models and artifacts disappear when the runtime resets. `memory.json` in this repository is what carries the measurements over.
- **Deterministic by design.** The three agents are plain Python classes, so the pipeline is predictable and testable. There is no LLM in the loop.

## Roadmap

**Done**

- Fetcher, quantizer and validator with a fallback ladder (NF4 + double quant, NF4, int8)
- Per-model measurement memory, so repeat requests return in seconds
- HTTP API with key auth, GPU lock, size cap and async jobs
- Planning endpoint (`/plan`) and a demo agent
- Signed reports (Ed25519) and artifact download with hash verification
- MCP server with plan, job and download tools
- Over 180 automated tests that need no GPU
- GGUF engine (llama.cpp, CPU) as a second mode, with its own cached measurements, signed receipts and a plan that compares both engines
- Six models across five families measured, plus an ARC-Easy spot-check on two

**Not done (future work)**

- A run of the service's own GGUF measuring path on a new model, GGUF on more and larger models, and GGUF speed on other machines and against bitsandbytes. GPTQ and AWQ were not tried.
- `llama.cpp` inside the Docker image. The GGUF engine needs it built or mounted separately.
- Task benchmarks built into the service and run on larger samples. Today the ARC-Easy check is a small manual run.
- Gemma and Llama. Access was not granted during testing, so no results are claimed.
- The Docker image built and run on a GPU host. The files exist but have never been built.
- A stable deployment with a fixed URL and a published signing key.
- The MCP server tested inside a desktop client. It was tested only with a Python client.

## Tech stack

Python, PyTorch, Hugging Face `transformers` and `huggingface_hub`, bitsandbytes, FastAPI, Uvicorn, Cloudflare quick tunnels, Model Context Protocol (MCP).
