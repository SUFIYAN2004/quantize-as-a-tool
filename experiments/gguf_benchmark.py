"""Measure GGUF quantization types against an fp16 GGUF of the same model.

Needs a built llama.cpp (llama-quantize and llama-perplexity) and the model's
Hugging Face weights. CPU is enough; a CUDA build is only faster.

    python experiments/gguf_benchmark.py --model Qwen/Qwen2.5-0.5B --llama-dir /content/llama.cpp

Each type is compared with the fp16 GGUF produced by the same tool, so the
percentages are comparable within a run but not with other evaluation setups.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

DEFAULT_TYPES = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M"]


def parse_ppl(text):
    """The final perplexity from llama-perplexity's output, or None."""
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", text or "")
    return float(m.group(1)) if m else None


def increase_pct(ppl, base):
    return round((ppl - base) / base * 100, 2)


def size_mb(path):
    return round(os.path.getsize(path) / 1e6)


def perplexity(binaries, gguf, text_file, chunks, ctx=512, threads=2):
    env = dict(os.environ, LD_LIBRARY_PATH=binaries)
    t = time.time()
    r = subprocess.run([os.path.join(binaries, "llama-perplexity"), "-m", gguf, "-f", text_file,
                        "-c", str(ctx), "--chunks", str(chunks), "-t", str(threads)],
                       capture_output=True, text=True, env=env)
    return parse_ppl(r.stdout + r.stderr), round(time.time() - t), (r.stderr or r.stdout)[-300:]


def prepare_text(path):
    if not os.path.exists(path):
        from datasets import load_dataset
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        with open(path, "w") as f:
            f.write("\n\n".join(data["text"]))


def convert(llama_dir, model, work):
    from huggingface_hub import snapshot_download
    hf_dir = os.path.join(work, "hf")
    snapshot_download(model, local_dir=hf_dir,
                      allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
    out = os.path.join(work, "model-f16.gguf")
    r = subprocess.run([sys.executable, os.path.join(llama_dir, "convert_hf_to_gguf.py"), hf_dir,
                        "--outfile", out, "--outtype", "f16"], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise SystemExit("conversion failed:\n" + (r.stderr or r.stdout)[-600:])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--llama-dir", default="/content/llama.cpp")
    ap.add_argument("--work", default="/content/gguf_work")
    ap.add_argument("--types", nargs="+", default=DEFAULT_TYPES)
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="gguf_results.json")
    args = ap.parse_args()

    binaries = os.path.join(args.llama_dir, "build", "bin")
    os.makedirs(args.work, exist_ok=True)
    text = os.path.join(args.work, "wiki.test.raw")
    prepare_text(text)
    src = convert(args.llama_dir, args.model, args.work)

    base, secs, tail = perplexity(binaries, src, text, args.chunks, threads=args.threads)
    if base is None:
        raise SystemExit("perplexity run failed:\n" + tail)
    print(f"f16     size={size_mb(src)} MB  ppl={base}  ({secs}s)", flush=True)
    rows = [{"type": "f16", "size_mb": size_mb(src), "ppl": base, "increase_pct": 0.0}]

    env = dict(os.environ, LD_LIBRARY_PATH=binaries)
    for t in args.types:
        out = os.path.join(args.work, f"model-{t}.gguf")
        subprocess.run([os.path.join(binaries, "llama-quantize"), src, out, t],
                       capture_output=True, text=True, env=env)
        ppl, secs, tail = perplexity(binaries, out, text, args.chunks, threads=args.threads) \
            if os.path.exists(out) else (None, 0, "quantize produced no file")
        if ppl is None:
            print(t, "failed:", tail)
            continue
        rows.append({"type": t, "size_mb": size_mb(out), "ppl": ppl, "increase_pct": increase_pct(ppl, base)})
        print(f"{t:<7} size={size_mb(out)} MB  ppl={ppl}  +{rows[-1]['increase_pct']}%  ({secs}s)", flush=True)

    with open(args.out, "w") as f:
        json.dump({"model": args.model, "chunks": args.chunks, "ctx": 512, "rows": rows}, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
