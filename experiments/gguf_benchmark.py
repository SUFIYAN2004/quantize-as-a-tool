"""Measure GGUF quantization types (and optionally speed) for one or more models.

Works with a Windows release zip of llama.cpp (a flat folder of .exe files) or a Linux build
(build/bin). It needs llama-quantize, llama-perplexity and, for speed, llama-bench, plus
llama.cpp's convert_hf_to_gguf.py. CPU is enough; a GPU build (Vulkan, CUDA) is only used for
the speed runs. Perplexity always runs with -ngl 0 so numbers stay comparable across machines.

Results are saved after every step, so an interrupted run resumes where it stopped.

    python experiments/gguf_benchmark.py --bin-dir C:\\llama --convert-script C:\\llama.cpp\\convert_hf_to_gguf.py

Each type is compared with the fp16 GGUF produced by the same tool, so percentages are
comparable within a run but not with other evaluation setups.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time

DEFAULT_MODELS = ["TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B",
                  "allenai/OLMo-1B-hf", "Qwen/Qwen2.5-Coder-1.5B"]
DEFAULT_TYPES = ["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0"]


def parse_ppl(text):
    """The final perplexity from llama-perplexity's output, or None."""
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", text or "")
    return float(m.group(1)) if m else None


def parse_bench(text):
    """{"pp_ts", "tg_ts"} (tokens per second) from llama-bench output, or None. JSON first, then the table."""
    text = text or ""
    pp = tg = None
    try:
        rows = json.loads(text[text.find("["):text.rfind("]") + 1])
    except ValueError:
        rows = None
    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict) or r.get("avg_ts") is None:
                continue
            if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
                pp = r["avg_ts"]
            elif r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
                tg = r["avg_ts"]
    if pp is None and tg is None:
        for kind, value in re.findall(r"\|\s*(pp|tg)\d+\s*\|\s*([0-9.]+)", text):
            if kind == "pp":
                pp = float(value)
            else:
                tg = float(value)
    if pp is None and tg is None:
        return None
    return {"pp_ts": None if pp is None else round(pp, 2), "tg_ts": None if tg is None else round(tg, 2)}


def increase_pct(ppl, base):
    return round((ppl - base) / base * 100, 2)


def size_mb(path):
    return round(os.path.getsize(path) / 1e6)


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def find_tool(bin_dir, name):
    for candidate in (name, name + ".exe"):
        path = os.path.join(bin_dir, candidate)
        if os.path.exists(path):
            return path
    listing = ", ".join(sorted(os.listdir(bin_dir))[:8]) if os.path.isdir(bin_dir) else "(folder does not exist)"
    raise FileNotFoundError(f"{name} not found in {bin_dir}. Found: {listing}")


class Bench:
    def __init__(self, bin_dir, convert_script, work, text_file, chunks=24, ctx=512, threads=None,
                 runner=None, downloader=None, speed=True, hardware="", log=print):
        self.bin_dir, self.convert_script, self.work, self.text_file = bin_dir, convert_script, work, text_file
        self.chunks, self.ctx, self.threads, self.speed, self.hardware = chunks, ctx, threads, speed, hardware
        self._run = runner or subprocess.run
        self._download = downloader or self._snapshot_download
        self.log = log

    @staticmethod
    def _snapshot_download(model_id, local_dir):
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, local_dir=local_dir,
                          allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])

    def run(self, cmd, cwd):
        os.makedirs(cwd, exist_ok=True)       # every command starts in a folder that exists
        return self._run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd)

    def threads_args(self):
        return ["-t", str(self.threads)] if self.threads else []

    def convert(self, model_id):
        folder = os.path.join(self.work, safe_name(model_id))
        out = os.path.join(folder, "model-f16.gguf")
        if os.path.exists(out):
            return out
        hf, partial = os.path.join(folder, "hf"), os.path.join(folder, "model-f16.part.gguf")
        os.makedirs(folder, exist_ok=True)
        self.log(f"  downloading {model_id} ...")
        self._download(model_id, hf)
        self.log("  converting to fp16 GGUF ...")
        r = self.run([sys.executable, self.convert_script, hf, "--outfile", partial, "--outtype", "f16"], folder)
        if r.returncode != 0 or not os.path.exists(partial):
            raise RuntimeError("conversion failed: " + ((r.stderr or r.stdout or "")[-400:]).strip())
        os.replace(partial, out)
        return out

    def quantize(self, src, dst, qtype):
        r = self.run([find_tool(self.bin_dir, "llama-quantize"), src, dst, qtype], os.path.dirname(dst))
        if r.returncode != 0 or not os.path.exists(dst):
            return False, ((r.stderr or r.stdout or "")[-300:]).strip()
        return True, ""

    def perplexity(self, gguf):
        t = time.time()
        cmd = [find_tool(self.bin_dir, "llama-perplexity"), "-m", gguf, "-f", self.text_file, "-c", str(self.ctx),
               "--chunks", str(self.chunks), "-ngl", "0"] + self.threads_args()
        r = self.run(cmd, os.path.dirname(gguf))
        return parse_ppl((r.stdout or "") + (r.stderr or "")), round(time.time() - t)

    def bench_speed(self, gguf, ngl):
        cmd = [find_tool(self.bin_dir, "llama-bench"), "-m", gguf, "-p", "512", "-n", "128", "-ngl", str(ngl),
               "-r", "2", "-o", "json"] + self.threads_args()
        return parse_bench(self.run(cmd, os.path.dirname(gguf)).stdout)

    def run_model(self, model_id, out_dir, types=None):
        types = list(types or DEFAULT_TYPES)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"gguf_{safe_name(model_id)}.json")
        data = {"model": model_id, "hardware": self.hardware, "chunks": self.chunks, "ctx": self.ctx,
                "rows": [], "speed": [], "errors": []}
        if os.path.exists(out_path):                       # resume
            with open(out_path, encoding="utf-8") as f:
                data.update(json.load(f))
            data.setdefault("speed", [])
            data.setdefault("errors", [])
        rows = {r["type"]: r for r in data["rows"]}

        def save():
            data["rows"] = [rows[t] for t in ["f16"] + types if t in rows]
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

        f16 = self.convert(model_id)
        if "f16" not in rows:
            ppl, secs = self.perplexity(f16)
            if ppl is None:
                raise RuntimeError("could not measure the fp16 baseline")
            rows["f16"] = {"type": "f16", "size_mb": size_mb(f16), "ppl": ppl, "increase_pct": 0.0}
            save()
            self.log(f"  f16     {rows['f16']['size_mb']} MB  ppl={ppl}  ({secs}s)")
        base = rows["f16"]["ppl"]
        folder = os.path.dirname(f16)
        files = {"f16": f16}
        for t in types:
            dst = os.path.join(folder, f"model-{t}.gguf")
            files[t] = dst
            if t in rows:
                continue
            ok, why = self.quantize(f16, dst, t) if not os.path.exists(dst) else (True, "")
            if not ok:
                data["errors"].append(f"{t}: quantize failed: {why}")
                save()
                self.log(f"  {t} failed to quantize")
                continue
            ppl, secs = self.perplexity(dst)
            if ppl is None:
                data["errors"].append(f"{t}: perplexity run failed")
                save()
                self.log(f"  {t} perplexity run failed")
                continue
            rows[t] = {"type": t, "size_mb": size_mb(dst), "ppl": ppl, "increase_pct": increase_pct(ppl, base)}
            save()
            self.log(f"  {t:<7} {rows[t]['size_mb']} MB  ppl={ppl}  +{rows[t]['increase_pct']}%  ({secs}s)")

        if self.speed:
            done = {(s["type"], s["ngl"]) for s in data["speed"]}
            for t in ["f16"] + types:
                if not os.path.exists(files.get(t, "")):
                    continue
                for ngl in (0, 99):
                    if (t, ngl) in done:
                        continue
                    res = self.bench_speed(files[t], ngl)
                    data["speed"].append({"type": t, "ngl": ngl, **(res or {"pp_ts": None, "tg_ts": None})})
                    save()
                    self.log(f"  speed {t:<7} ngl={ngl:<2} {res}")
        save()
        return data


def summary_markdown(results):
    """One table of file size and quality loss per model, then one of speed."""
    types = DEFAULT_TYPES
    lines = ["| Model | f16 | " + " | ".join(types) + " |", "|---|---|" + "---|" * len(types)]
    for d in results:
        rows = {r["type"]: r for r in d["rows"]}
        cells = []
        for t in types:
            r = rows.get(t)
            cells.append(f"{r['size_mb']} MB, +{r['increase_pct']}%" if r else "n/a")
        base = f"{rows['f16']['size_mb']} MB" if "f16" in rows else "n/a"
        lines.append(f"| {d['model']} | {base} | " + " | ".join(cells) + " |")
    speed_rows = [(d["model"], s) for d in results for s in d.get("speed", [])]
    if speed_rows:
        lines += ["", "| Model | Type | GPU layers | Prompt tokens/s | Generation tokens/s |", "|---|---|---|---|---|"]
        for model, s in speed_rows:
            lines.append(f"| {model} | {s['type']} | {s['ngl']} | {s.get('pp_ts')} | {s.get('tg_ts')} |")
    return "\n".join(lines)


def prepare_text(path):
    if not os.path.exists(path):
        from datasets import load_dataset
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(data["text"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", required=True, help="folder with llama-quantize, llama-perplexity, llama-bench")
    ap.add_argument("--convert-script", required=True, help="path to llama.cpp's convert_hf_to_gguf.py")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--types", nargs="+", default=DEFAULT_TYPES)
    ap.add_argument("--work", default="gguf_work")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--hardware", default=platform.processor() or platform.platform())
    args = ap.parse_args()

    for tool in ("llama-quantize", "llama-perplexity") + (() if args.no_speed else ("llama-bench",)):
        find_tool(args.bin_dir, tool)
    if not os.path.exists(args.convert_script):
        raise SystemExit(f"convert script not found: {args.convert_script}")
    os.makedirs(args.work, exist_ok=True)
    text = os.path.abspath(os.path.join(args.work, "wiki.test.raw"))
    prepare_text(text)
    bench = Bench(os.path.abspath(args.bin_dir), os.path.abspath(args.convert_script), os.path.abspath(args.work),
                  text, args.chunks, 512, args.threads, speed=not args.no_speed, hardware=args.hardware)
    results, failed = [], []
    for model in args.models:
        print(f"\n== {model}", flush=True)
        try:
            results.append(bench.run_model(model, args.out_dir, args.types))
        except Exception as e:                      # keep going: one bad model must not stop the rest
            failed.append((model, str(e)))
            print(f"  FAILED: {e}", flush=True)
    print("\n" + summary_markdown(results))
    for model, why in failed:
        print(f"\nFAILED {model}: {why}")
    print(f"\nResults are in {args.out_dir}. Merge them into memory.json with experiments/merge_gguf_results.py")


if __name__ == "__main__":
    main()
