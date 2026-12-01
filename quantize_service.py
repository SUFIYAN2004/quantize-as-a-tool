import os, json, time, math, gc, shutil, hashlib, secrets, threading, warnings
warnings.filterwarnings("ignore")
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MEM = os.environ.get("MEM_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json"))
MAX_PARAMS_M = 3000
WEIGHT_SUFFIXES = (".safetensors", ".gguf")
api = HfApi()

# ---------------- helpers ----------------
def free_gpu():
    gc.collect(); torch.cuda.empty_cache()

def dir_size_gb(path):
    return round(sum(os.path.getsize(os.path.join(r, f))
                     for r, _, fs in os.walk(path) for f in fs) / 1e9, 3)

def folder_sha256(path):
    h = hashlib.sha256()
    for f in sorted(os.listdir(path)):
        if f.endswith(WEIGHT_SUFFIXES):
            with open(os.path.join(path, f), "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
    return h.hexdigest()

_WIKI = None
def eval_perplexity(model, tok, max_tokens=40000, seq_len=512):
    global _WIKI
    if _WIKI is None:
        from datasets import load_dataset
        d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        _WIKI = "\n\n".join(d["text"])
    ids = tok(_WIKI, return_tensors="pt").input_ids[:, :max_tokens]
    nll, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, ids.size(1) - 1, seq_len):
            chunk = ids[:, i:i + seq_len].to("cuda")
            if chunk.size(1) < 2:
                break
            out = model(chunk, labels=chunk)
            n = chunk.size(1) - 1
            nll += out.loss.item() * n
            count += n
    return math.exp(nll / count)

# ---------------- agent 1: fetcher ----------------
def _fetch_raw(model_id):
    info = api.model_info(model_id, files_metadata=True)
    files = {s.rfilename: (s.size or 0) for s in info.siblings}
    st = {n: s for n, s in files.items() if n.endswith(".safetensors")}
    pk = {n: s for n, s in files.items() if n.endswith((".bin", ".pt", ".pth", ".pkl"))}
    with open(hf_hub_download(model_id, "config.json")) as f:
        cfg = json.load(f)
    params = None
    if getattr(info, "safetensors", None) and info.safetensors.total:
        params = info.safetensors.total
    elif st:
        params = int(sum(st.values()) / 2)
    flags = []
    if cfg.get("auto_map"): flags.append("REMOTE_CODE: needs trust_remote_code")
    if pk and not st: flags.append("PICKLE_ONLY: unsafe weights")
    if getattr(info, "gated", False): flags.append("GATED: needs license and token")
    if cfg.get("quantization_config"): flags.append("ALREADY_QUANTIZED")
    return {
        "model_id": model_id,
        "architecture": (cfg.get("architectures") or ["?"])[0],
        "params_millions": round(params / 1e6, 1) if params else None,
        "flags": flags,
        "safe_to_proceed": not any(x.startswith(("REMOTE_CODE", "PICKLE_ONLY", "GATED", "ALREADY_QUANTIZED")) for x in flags),
    }

def fetch_model_report(model_id):
    try:
        rep = _fetch_raw(model_id)
    except Exception as e:
        n = type(e).__name__
        flag = ("GATED: needs license acceptance and an HF token" if n == "GatedRepoError"
                else "NOT_FOUND: repo does not exist or is private" if n in ("RepositoryNotFoundError", "HfHubHTTPError")
                else f"FETCH_ERROR: {n}")
        return {"model_id": model_id, "params_millions": None, "flags": [flag], "safe_to_proceed": False}
    if rep["params_millions"] and rep["params_millions"] > MAX_PARAMS_M:
        rep["flags"].append(f"TOO_LARGE: {rep['params_millions']}M params > {MAX_PARAMS_M}M limit")
        rep["safe_to_proceed"] = False
    return rep

# ---------------- agent 2: quantizer (with memory) ----------------
def build_ladder():
    return [
        ("nf4+double_quant", BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)),
        ("nf4", BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.float16)),
        ("int8", BitsAndBytesConfig(load_in_8bit=True)),
    ]

def mem_load():
    if not os.path.exists(MEM):
        return {}
    with open(MEM) as f:
        return json.load(f)

def mem_save(m):
    os.makedirs(os.path.dirname(MEM), exist_ok=True)
    with open(MEM, "w") as f:
        json.dump(m, f, indent=2)

def quantize_smart(model_id, budget=10.0, bits="auto", out_dir="/content/out_model"):
    mem = mem_load()
    entry = mem.setdefault(model_id, {"configs": {}})
    tok = AutoTokenizer.from_pretrained(model_id)
    ladder = build_ladder()
    if bits in (4, 8):
        ladder = [(n, c) for n, c in ladder if n.startswith("nf4") == (bits == 4)]
    if "fp16_ppl" not in entry:
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda")
        entry["fp16_gb"] = round(base.get_memory_footprint() / 1e9, 3)
        entry["fp16_ppl"] = eval_perplexity(base, tok)
        del base; free_gpu(); mem_save(mem)
    attempts, winner = [], None
    for name, cfg in ladder:
        known = entry["configs"].get(name)
        if known and known["ppl_increase_pct"] > budget:
            attempts.append({"config": name, **known, "source": "memory", "verdict": "FAIL"})
            continue
        qm = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=cfg, device_map="cuda")
        if known:
            res, src = dict(known), "memory"
        else:
            q_ppl = eval_perplexity(qm, tok)
            res = {"ppl_increase_pct": round((q_ppl - entry["fp16_ppl"]) / entry["fp16_ppl"] * 100, 2),
                   "size_gb": round(qm.get_memory_footprint() / 1e9, 3)}
            entry["configs"][name] = res; mem_save(mem); src = "measured"
        ok = res["ppl_increase_pct"] <= budget
        attempts.append({"config": name, **res, "source": src, "verdict": "PASS" if ok else "FAIL"})
        print(f"[{name}] +{res['ppl_increase_pct']}% size={res['size_gb']} GB -> {'PASS' if ok else 'FAIL'} ({src})")
        if ok:
            if os.path.exists(out_dir): shutil.rmtree(out_dir)
            qm.save_pretrained(out_dir); tok.save_pretrained(out_dir)
            winner = name; del qm; free_gpu(); break
        del qm; free_gpu()
    return {
        "model_id": model_id, "budget_pct": budget, "bits_requested": bits,
        "fp16_size_gb": entry["fp16_gb"], "winner": winner,
        "winner_stats": entry["configs"].get(winner), "attempts": attempts,
        "artifact_dir": out_dir if winner else None,
        "artifact_sha256": folder_sha256(out_dir) if winner else None,
        "status": "SUCCESS" if winner else "NO_CONFIG_MET_BUDGET",
    }

# ---------------- agent 3: validator ----------------
def verify_artifact(artifact_dir, expected_sha256):
    ok = os.path.exists(artifact_dir) and folder_sha256(artifact_dir) == expected_sha256
    return {"hash_matches": ok, "size_gb": dir_size_gb(artifact_dir) if ok else None}

# ---------------- service ----------------
from fastapi import FastAPI
from pydantic import BaseModel
from starlette.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
import gguf_engine
from budget_planner import plan_from_memory

app = FastAPI(title="Quantize-as-a-tool")
ARTIFACT_ROOT = os.environ.get("ARTIFACT_ROOT", "/content/artifacts")
gpu_lock = threading.Lock()

class Req(BaseModel):
    model_id: str
    accuracy_budget_pct: float = 10.0
    bits: str = "auto"              # bitsandbytes engine only
    engine: str = "bitsandbytes"    # "bitsandbytes" or "gguf"

def _wiki_text_file(root):
    """WikiText-2 test text on disk for llama-perplexity (the same text the other engine scores)."""
    global _WIKI
    path = os.path.join(root, "wiki.test.raw")
    if not os.path.exists(path):
        if _WIKI is None:
            from datasets import load_dataset
            d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            _WIKI = "\n\n".join(d["text"])
        os.makedirs(root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(_WIKI)
    return path

def _quantize_gguf(model_id, budget, out_dir):
    tools = gguf_engine.LlamaCpp()
    tools.check()
    chunks = int(os.environ.get("GGUF_CHUNKS", gguf_engine.DEFAULT_CHUNKS))
    return gguf_engine.quantize_gguf(model_id, budget, out_dir, tools, mem_load, mem_save,
                                     _wiki_text_file(tools.work_root), folder_sha256, chunks=chunks)

@app.post("/quantize")
def quantize_endpoint(req: Req):
    engine = (getattr(req, "engine", None) or "bitsandbytes").lower()
    if engine not in gguf_engine.ENGINES:
        return {"status": "REFUSED", "flags": [f"UNKNOWN_ENGINE: {req.engine}"]}
    insp = fetch_model_report(req.model_id)
    if not insp["safe_to_proceed"]:
        return {"status": "REFUSED", "flags": insp["flags"]}
    if engine == "gguf":
        limit = float(os.environ.get("GGUF_MAX_PARAMS_M", gguf_engine.DEFAULT_MAX_PARAMS_M))
        params = insp.get("params_millions")
        if params and params > limit:
            return {"status": "REFUSED",
                    "flags": [f"TOO_LARGE_FOR_GGUF: {params}M params > {limit:.0f}M limit"]}
    bits = int(req.bits) if req.bits in ("4", "8") else "auto"
    suffix = "_gguf" if engine == "gguf" else ""
    out_dir = f"{ARTIFACT_ROOT}/{req.model_id.replace('/', '_')}_{req.accuracy_budget_pct}{suffix}"
    with gpu_lock:
        try:
            if engine == "gguf":
                result = _quantize_gguf(req.model_id, req.accuracy_budget_pct, out_dir)
            else:
                result = quantize_smart(req.model_id, req.accuracy_budget_pct, bits, out_dir)
        except gguf_engine.EngineUnavailable as e:
            return {"status": "ENGINE_UNAVAILABLE", "detail": str(e)}
        except gguf_engine.EngineError as e:
            return {"status": "ENGINE_FAILED", "detail": str(e)}
        result.setdefault("engine", engine)
        result.setdefault("hash_scope", gguf_engine.HASH_SCOPE)
        if result.get("artifact_dir"):
            # Inside the signed report, so a caller knows which folder the receipt covers.
            result["artifact_id"] = os.path.basename(result["artifact_dir"])
        return sign_report(result)

@app.get("/health")
def health():
    return {"ok": True}

class PlanReq(BaseModel):
    accuracy_budget_pct: float = 10.0
    max_size_gb: float | None = None
    model_ids: list[str] | None = None
    engines: list[str] | None = None     # default: bitsandbytes only; add "gguf" to compare

@app.post("/plan")
def plan_endpoint(req: PlanReq):
    """Cheap, GPU-free: which already-measured models fit these limits?"""
    engines = [e.lower() for e in (req.engines or ["bitsandbytes"])]
    unknown = [e for e in engines if e not in gguf_engine.ENGINES]
    if unknown:
        return JSONResponse({"status": "BAD_REQUEST", "detail": f"unknown engine(s): {unknown}"},
                            status_code=400)
    return sign_report(plan_from_memory(mem_load(), req.accuracy_budget_pct,
                                        req.max_size_gb, req.model_ids, engines))

import re
import tempfile
import zipfile

_ARTIFACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")

def _artifact_folder(artifact_id):
    """Map an artifact id to a folder directly inside ARTIFACT_ROOT, or None."""
    if not _ARTIFACT_ID.match(artifact_id or ""):
        return None
    root = os.path.realpath(ARTIFACT_ROOT)
    path = os.path.realpath(os.path.join(root, artifact_id))
    if os.path.dirname(path) != root or not os.path.isdir(path):
        return None
    return path

def _zip_folder(folder):
    """Plain (uncompressed) zip of the folder's files; weights do not compress."""
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(os.listdir(folder)):
            full = os.path.join(folder, name)
            if os.path.isfile(full) and not os.path.islink(full):
                z.write(full, arcname=name)
    return tmp

@app.get("/artifacts/{artifact_id}")
def download_artifact(artifact_id: str):
    """Download a finished artifact (weights, config, tokenizer) as a zip."""
    folder = _artifact_folder(artifact_id)
    if folder is None:
        return JSONResponse({"status": "NOT_FOUND"}, status_code=404)
    tmp = _zip_folder(folder)
    return FileResponse(tmp, media_type="application/zip", filename=f"{artifact_id}.zip",
                        background=BackgroundTask(os.remove, tmp))

class KeyGate:
    def __init__(self, inner, key):
        self.inner, self.key = inner, key.encode()
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and (scope["path"] in ("/quantize", "/plan") or scope["path"].startswith(("/jobs", "/artifacts"))):
            supplied = dict(scope["headers"]).get(b"x-api-key", b"")
            if not secrets.compare_digest(supplied, self.key):
                await JSONResponse({"status": "UNAUTHORIZED"}, status_code=401)(scope, receive, send)
                return
        await self.inner(scope, receive, send)


import uuid
JOBS = {}

def _run_job(job_id, req):
    JOBS[job_id]["status"] = "RUNNING"
    try:
        JOBS[job_id]["result"] = quantize_endpoint(req)
        JOBS[job_id]["status"] = "DONE"
    except Exception as e:
        JOBS[job_id]["status"] = "FAILED"
        JOBS[job_id]["error"] = type(e).__name__

@app.post("/jobs")
def submit_job(req: Req):
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "QUEUED", "model_id": req.model_id}
    threading.Thread(target=_run_job, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id, "status": "QUEUED"}

@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    j = JOBS.get(job_id)
    return j if j else JSONResponse({"status": "NOT_FOUND"}, status_code=404)


from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
import base64, datetime

KEY_PATH = os.environ.get("SIGNING_KEY_PATH", "/content/signing_key.pem")

def _load_signing_key():
    if os.path.exists(KEY_PATH):
        with open(KEY_PATH, "rb") as f:
            return serialization.load_pem_private_key(f.read(), password=None)
    k = Ed25519PrivateKey.generate()
    with open(KEY_PATH, "wb") as f:
        f.write(k.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return k

_SIGN_KEY = _load_signing_key()
_PUB_B64 = base64.b64encode(_SIGN_KEY.public_key().public_bytes(
    serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()

def _canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()

def sign_report(result):
    if result.get("status") not in ("SUCCESS", "NO_CONFIG_MET_BUDGET", "PLAN"):
        return result
    body = {k: v for k, v in result.items() if k != "signature"}
    body["signed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    sig = _SIGN_KEY.sign(_canon(body))
    body["signature"] = {"alg": "ed25519", "public_key": _PUB_B64, "value": base64.b64encode(sig).decode()}
    return body

@app.get("/public-key")
def public_key():
    return {"alg": "ed25519", "public_key": _PUB_B64}

def start_service(port=8000, tunnel=True):
    import uvicorn
    key = secrets.token_urlsafe(24)
    with open("/content/api_key.txt", "w") as f:
        f.write(key)
    server = uvicorn.Server(uvicorn.Config(KeyGate(app, key), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    time.sleep(4)
    url = None
    if tunnel:
        from pycloudflared import try_cloudflare
        url = try_cloudflare(port=port).tunnel
        with open("/content/public_url.txt", "w") as f:
            f.write(url)
    return server, key, url
