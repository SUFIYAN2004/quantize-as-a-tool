"""GGUF engine: convert a Hugging Face model to GGUF, quantize it with llama.cpp, measure it.

Same rule as the bitsandbytes engine: walk a ladder from the smallest type up and stop at
the first type whose perplexity increase (against the fp16 GGUF from the same tool) is
within the accuracy budget. CPU is enough; llama.cpp must be built (see the README).

Everything that touches llama.cpp lives in LlamaCpp, so quantize_gguf() can be tested
with a fake tool object and no llama.cpp at all.
"""
import os
import re
import shutil
import subprocess
import sys

ENGINES = ("bitsandbytes", "gguf")
GGUF_LADDER = ["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0"]      # smallest first
DEFAULT_CHUNKS = 24                                          # about 12,000 tokens at context 512
CONTEXT = 512
DEFAULT_MAX_PARAMS_M = 2000                                  # CPU measurement time grows with size
HASH_SCOPE = "weight files only (*.safetensors, *.gguf), sorted by name"


class EngineError(RuntimeError):
    """The engine ran and something failed (conversion, quantization, measurement)."""


class EngineUnavailable(EngineError):
    """llama.cpp is not built or not found."""


def parse_ppl(text):
    """The final perplexity from llama-perplexity's output, or None."""
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", text or "")
    return float(m.group(1)) if m else None


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def _tail(result):
    return ((getattr(result, "stderr", "") or getattr(result, "stdout", "") or "")[-400:]).strip()


class LlamaCpp:
    """Thin wrapper over the llama.cpp tools. Every command runs in a folder that exists."""

    def __init__(self, llama_dir=None, work_root=None, threads=None, runner=None, downloader=None,
                 bin_dir=None, convert_script=None):
        self.dir = llama_dir or os.environ.get("LLAMA_CPP_DIR", "/content/llama.cpp")
        # A source build keeps its tools in build/bin. A Windows release zip is one flat folder:
        # point LLAMA_CPP_BIN at it, and LLAMA_CPP_CONVERT at convert_hf_to_gguf.py.
        self.bin = bin_dir or os.environ.get("LLAMA_CPP_BIN") or os.path.join(self.dir, "build", "bin")
        self.convert_script = (convert_script or os.environ.get("LLAMA_CPP_CONVERT")
                               or os.path.join(self.dir, "convert_hf_to_gguf.py"))
        self.work_root = work_root or os.environ.get("GGUF_WORK_DIR", "/content/gguf_work")
        self.threads = int(threads or os.environ.get("GGUF_THREADS") or os.cpu_count() or 2)
        self._run = runner or subprocess.run
        self._download = downloader or self._snapshot_download

    def tool(self, name):
        """Path to a llama.cpp tool, with or without the Windows .exe suffix."""
        for candidate in (name, name + ".exe"):
            path = os.path.join(self.bin, candidate)
            if os.path.exists(path):
                return path
        return os.path.join(self.bin, name)       # not found: the caller reports this path

    def check(self):
        needed = [self.tool("llama-quantize"), self.tool("llama-perplexity"), self.convert_script]
        missing = [p for p in needed if not os.path.exists(p)]
        if missing:
            raise EngineUnavailable("llama.cpp is not built here. Missing: " + ", ".join(missing))

    def _env(self):
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = self.bin + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        return env

    @staticmethod
    def _snapshot_download(model_id, local_dir):
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, local_dir=local_dir,
                          allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])

    def work_dir(self, model_id):
        return os.path.join(self.work_root, safe_name(model_id))

    def convert(self, model_id):
        """fp16 GGUF of the model. Cached: a finished file is reused."""
        work = self.work_dir(model_id)
        out = os.path.join(work, "model-f16.gguf")
        if os.path.exists(out):
            return out
        hf = os.path.join(work, "hf")
        os.makedirs(work, exist_ok=True)
        self._download(model_id, hf)
        partial = os.path.join(work, "model-f16.part.gguf")
        r = self._run([sys.executable, self.convert_script, hf, "--outfile", partial, "--outtype", "f16"],
                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                      cwd=work, env=self._env())
        if r.returncode != 0 or not os.path.exists(partial):
            raise EngineError("conversion to GGUF failed: " + _tail(r))
        os.replace(partial, out)               # a crashed run never leaves a file that looks finished
        shutil.rmtree(hf, ignore_errors=True)
        return out

    def quantize(self, src, dst, qtype):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        r = self._run([self.tool("llama-quantize"), src, dst, qtype],
                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                      cwd=os.path.dirname(dst), env=self._env())
        if r.returncode != 0 or not os.path.exists(dst):
            raise EngineError(f"quantizing to {qtype} failed: " + _tail(r))
        return dst

    def perplexity(self, gguf, text_file, chunks):
        r = self._run([self.tool("llama-perplexity"), "-m", gguf, "-f", text_file,
                       "-c", str(CONTEXT), "--chunks", str(chunks), "-t", str(self.threads)],
                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                      cwd=os.path.dirname(gguf), env=self._env())
        return parse_ppl((r.stdout or "") + (r.stderr or ""))


def quantize_gguf(model_id, budget, out_dir, tools, mem_load, mem_save, text_file, hash_folder,
                  chunks=DEFAULT_CHUNKS, ladder=None):
    """Smallest GGUF type within `budget` percent perplexity increase, saved in `out_dir`.

    Measurements are cached in memory under entry["gguf"], separate from bitsandbytes."""
    ladder = list(ladder or GGUF_LADDER)
    mem = mem_load()
    entry = mem.setdefault(model_id, {"configs": {}})
    g = entry.setdefault("gguf", {"configs": {}})
    g.setdefault("configs", {})
    use_chunks = g.get("chunks", chunks)        # keep measuring the way the baseline was measured

    f16 = None

    def f16_file():
        nonlocal f16
        if f16 is None:
            f16 = tools.convert(model_id)
        return f16

    if "f16_ppl" not in g:
        path = f16_file()
        base = tools.perplexity(path, text_file, use_chunks)
        if base is None:
            raise EngineError("could not measure the fp16 GGUF baseline")
        g.update({"f16_ppl": base, "f16_gb": round(os.path.getsize(path) / 1e9, 3), "chunks": use_chunks})
        mem_save(mem)

    work = tools.work_dir(model_id)
    attempts, winner, winner_path = [], None, None
    for qtype in ladder:
        known = g["configs"].get(qtype)
        if known and known["ppl_increase_pct"] > budget:
            attempts.append({"config": qtype, **known, "source": "memory", "verdict": "FAIL"})
            continue
        candidate = os.path.join(work, f"candidate-{qtype}.gguf")
        tools.quantize(f16_file(), candidate, qtype)
        if known:                                   # known to pass: the file is still needed as the artifact
            res, source = dict(known), "memory"
        else:
            ppl = tools.perplexity(candidate, text_file, use_chunks)
            if ppl is None:
                if os.path.exists(candidate):
                    os.remove(candidate)
                raise EngineError(f"could not measure {qtype}")
            res = {"ppl_increase_pct": round((ppl - g["f16_ppl"]) / g["f16_ppl"] * 100, 2),
                   "size_gb": round(os.path.getsize(candidate) / 1e9, 3)}
            g["configs"][qtype] = res
            mem_save(mem)
            source = "measured"
        ok = res["ppl_increase_pct"] <= budget
        attempts.append({"config": qtype, **res, "source": source, "verdict": "PASS" if ok else "FAIL"})
        if ok:
            winner, winner_path = qtype, candidate
            break
        os.remove(candidate)

    artifact_dir = sha = None
    if winner:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir)
        shutil.move(winner_path, os.path.join(out_dir, f"{safe_name(model_id)}-{winner}.gguf"))
        artifact_dir, sha = out_dir, hash_folder(out_dir)
    return {
        "model_id": model_id, "budget_pct": budget, "engine": "gguf",
        "fp16_size_gb": g.get("f16_gb"), "winner": winner,
        "winner_stats": g["configs"].get(winner) if winner else None,
        "attempts": attempts, "artifact_dir": artifact_dir, "artifact_sha256": sha,
        "hash_scope": HASH_SCOPE,
        "status": "SUCCESS" if winner else "NO_CONFIG_MET_BUDGET",
    }
