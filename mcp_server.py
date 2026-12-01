"""MCP server for the Quantize-as-a-Tool service.

Environment:
  QUANTIZE_URL, QUANTIZE_API_KEY   where the service is and how to call it (required)
  QUANTIZE_PUBLIC_KEY              the service's signing key, pinned in advance (recommended)
  QUANTIZE_DOWNLOAD_DIR            where downloads go (default ./quantize_downloads)
"""
import os
from typing import Optional

import requests
from mcp.server.fastmcp import FastMCP

from agent_client import download_artifact as _download
from agent_client import slim_plan
from verify_report import verify_report

URL = os.environ.get("QUANTIZE_URL", "").rstrip("/")
KEY = os.environ.get("QUANTIZE_API_KEY", "")
PINNED_KEY = os.environ.get("QUANTIZE_PUBLIC_KEY", "")
DOWNLOAD_DIR = os.path.abspath(os.environ.get("QUANTIZE_DOWNLOAD_DIR", "quantize_downloads"))

mcp = FastMCP("quantize-as-a-tool")
RECEIPTS = {}   # artifact_id -> signed receipt, filled when a SUCCESS result is fetched


def _call(method, path, **kw):
    if not URL or not KEY:
        return None, {"status": "ERROR", "detail": "Set QUANTIZE_URL and QUANTIZE_API_KEY."}
    try:
        r = requests.request(method, URL + path, headers={"X-API-Key": KEY}, timeout=120, **kw)
    except requests.RequestException as e:
        return None, {"status": "ERROR", "detail": "Service unreachable: " + type(e).__name__}
    if r.status_code == 401:
        return None, {"status": "UNAUTHORIZED", "detail": "Wrong API key."}
    if r.status_code == 404:
        return None, {"status": "NOT_FOUND", "detail": "Unknown id (the service may have restarted)."}
    if r.status_code != 200:
        return None, {"status": "ERROR", "detail": "HTTP " + str(r.status_code)}
    return r.json(), None


def _trusted_key():
    """(key, source). A pinned key is independent trust; otherwise the key the service advertises."""
    if PINNED_KEY:
        return PINNED_KEY, "pinned"
    data, err = _call("GET", "/public-key")
    if err or not data:
        return None, "unavailable"
    return data.get("public_key"), "advertised by the service (not pinned)"


def _slim_result(d: dict) -> dict:
    keep = ["status", "model_id", "winner", "winner_stats", "fp16_size_gb", "budget_pct",
            "artifact_id", "artifact_sha256", "hash_scope", "engine", "signed_at", "flags", "detail"]
    out = {k: d[k] for k in keep if k in d}
    out["attempts"] = [{k: a[k] for k in ("config", "ppl_increase_pct", "size_gb", "verdict") if k in a}
                       for a in d.get("attempts", [])]
    return out


def _check_and_remember(result: dict) -> dict:
    """Slim a result, verify its signature, and keep the receipt for download_artifact."""
    out = _slim_result(result)
    if result.get("signature"):
        key, source = _trusted_key()
        out["signature_verified"] = bool(key) and verify_report(result, key)
        out["key_source"] = source
        if result.get("status") == "SUCCESS" and result.get("artifact_id"):
            RECEIPTS[result["artifact_id"]] = result
    return out


@mcp.tool()
def service_health() -> dict:
    """Check whether the quantization service is reachable."""
    data, err = _call("GET", "/health")
    return err or data


@mcp.tool()
def plan_models(accuracy_budget_pct: float = 10.0, max_size_gb: Optional[float] = None,
                model_ids: Optional[list[str]] = None, engines: Optional[list[str]] = None) -> dict:
    """Ask which already-measured models fit your limits, without starting any job.

    accuracy_budget_pct is the largest perplexity increase you accept. max_size_gb is the
    memory available for weights (excludes activations and the KV cache). model_ids
    optionally limits the question to some models. engines is ["bitsandbytes"] by default;
    add "gguf" to compare both (each entry says which engine it is). Returns `recommended` (best quality
    that fits), `fits` (best first) and `rejected` with a reason for each (too_big,
    over_budget, not_measured), plus `signature_verified`. Instant and free: use it
    before submit_quantize_job.
    """
    body = {"accuracy_budget_pct": accuracy_budget_pct, "max_size_gb": max_size_gb,
            "model_ids": model_ids, "engines": engines}
    data, err = _call("POST", "/plan", json=body)
    if err:
        return err
    key, source = _trusted_key()
    verified = (verify_report(data, key) if key else None)
    out = slim_plan(data, verified)
    out["key_source"] = source
    return out


@mcp.tool()
def submit_quantize_job(model_id: str, accuracy_budget_pct: float = 10.0, bits: str = "auto",
                        engine: str = "bitsandbytes") -> dict:
    """Start compressing a Hugging Face model (up to 3B params) to 4-bit or 8-bit.

    Returns a job_id immediately. The work can take several minutes for a new
    model, so call get_quantize_job(job_id) every 10-30 seconds until the status
    is DONE or FAILED. accuracy_budget_pct is the largest perplexity increase
    you accept. bits is "auto", "4" or "8" (bitsandbytes only). engine is "bitsandbytes"
    (GPU, up to 3B) or "gguf" (llama.cpp, CPU, up to 2B, usually smaller at the same
    quality, slow for a new model).
    """
    data, err = _call("POST", "/jobs", json={"model_id": model_id, "engine": engine,
                      "accuracy_budget_pct": accuracy_budget_pct, "bits": bits})
    return err or data


@mcp.tool()
def get_quantize_job(job_id: str) -> dict:
    """Check a job. Status is QUEUED, RUNNING, DONE or FAILED. When DONE, `result` holds
    the chosen format, measured size, perplexity change, artifact_id and artifact SHA-256
    (or REFUSED with flags), and `signature_verified` says whether the signed receipt
    checks out. A SUCCESS result can then be fetched with download_artifact."""
    data, err = _call("GET", "/jobs/" + job_id)
    if err:
        return err
    out = {"job_id": job_id, "status": data.get("status"), "model_id": data.get("model_id")}
    if data.get("result"):
        out["result"] = _check_and_remember(data["result"])
    if data.get("error"):
        out["error"] = data["error"]
    return out


@mcp.tool()
def quantize_model(model_id: str, accuracy_budget_pct: float = 10.0, bits: str = "auto",
                   engine: str = "bitsandbytes") -> dict:
    """Synchronous version. Only use for models already measured (fast). For new
    models use submit_quantize_job, because long requests can time out."""
    data, err = _call("POST", "/quantize", json={"model_id": model_id, "engine": engine,
                      "accuracy_budget_pct": accuracy_budget_pct, "bits": bits})
    return err or _check_and_remember(data)


@mcp.tool()
def download_artifact(artifact_id: str) -> dict:
    """Download a finished artifact into the local download folder and verify it.

    Use the artifact_id from a SUCCESS result you already fetched in this session. The
    receipt's signature is checked before downloading and the weights' SHA-256 after.
    Returns {"status": "OK", "path": ...} or {"status": "FAILED", "reason": ...}.
    Note: the hash covers the weights only, not config.json or the tokenizer files.
    """
    receipt = RECEIPTS.get(artifact_id)
    if receipt is None:
        return {"status": "ERROR", "detail": "No receipt for this artifact_id in this session. "
                "Fetch the finished job with get_quantize_job first."}
    if not URL or not KEY:
        return {"status": "ERROR", "detail": "Set QUANTIZE_URL and QUANTIZE_API_KEY."}
    key, source = _trusted_key()
    if not key:
        return {"status": "ERROR", "detail": "Could not get the service's public key."}
    out = _download(URL, KEY, receipt, key, DOWNLOAD_DIR)
    out["key_source"] = source
    return out


if __name__ == "__main__":
    mcp.run()
