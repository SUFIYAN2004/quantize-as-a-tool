"""Client-side helpers for agents: tidy plans, and safe, verified artifact download.

Needs `requests` and `cryptography`. No MCP and no GPU. Used by mcp_server.py and
demo_agent.py.
"""
import os
import re
import shutil
import tempfile
import zipfile

import requests

from verify_report import verify_artifact_folder, verify_report

ARTIFACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")
DEFAULT_MAX_BYTES = 16 * 1024 ** 3


def slim_plan(plan, verified=None):
    """Keep what an agent needs from a /plan response."""
    keys = ("status", "budget_pct", "max_size_gb", "engines", "size_basis", "recommended", "smallest",
            "fits", "rejected")
    out = {k: plan[k] for k in keys if k in plan}
    out["signature_verified"] = verified      # True, False, or None when no key was available
    return out


def safe_extract(zip_path, dest, max_bytes=DEFAULT_MAX_BYTES):
    """Extract a flat archive into `dest`. Refuses nested paths, odd names and oversized content."""
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        infos = z.infolist()
        for info in infos:
            name = info.filename
            if (not name or name in (".", "..") or name != os.path.basename(name)
                    or "\\" in name or ":" in name or info.is_dir()):
                raise ValueError(f"unsafe or nested entry in archive: {name!r}")
        written = 0
        for info in infos:
            with z.open(info) as src, open(os.path.join(dest, info.filename), "wb") as out:
                while True:
                    block = src.read(1 << 20)
                    if not block:
                        break
                    written += len(block)
                    if written > max_bytes:      # counted while copying, so a lying header cannot help
                        raise ValueError("archive is larger than the allowed size")
                    out.write(block)


def download_artifact(base_url, api_key, receipt, trusted_public_key, dest_root,
                      max_bytes=DEFAULT_MAX_BYTES, timeout=600):
    """Download the artifact a signed receipt covers and verify it.

    Order of checks: the receipt's signature first (before any download), then the
    archive's shape, then the weights' SHA-256 against the receipt. On any failure the
    extracted files are deleted. Returns {"status": "OK", "path": ...} or
    {"status": "FAILED", "reason": ...}.
    """
    def fail(reason):
        return {"status": "FAILED", "reason": reason}

    if not verify_report(receipt, trusted_public_key):
        return fail("receipt signature is not valid for the trusted key")
    if receipt.get("status") != "SUCCESS":
        return fail("receipt is not a SUCCESS result")
    artifact_id = receipt.get("artifact_id")
    if not isinstance(artifact_id, str) or not ARTIFACT_ID.match(artifact_id):
        return fail("receipt has no valid artifact_id")

    root = os.path.abspath(dest_root)
    target = os.path.join(root, artifact_id)
    try:
        r = requests.get(f"{base_url.rstrip('/')}/artifacts/{artifact_id}",
                         headers={"X-API-Key": api_key}, stream=True, timeout=timeout)
    except requests.RequestException as e:
        return fail(f"service unreachable: {type(e).__name__}")

    tmp_zip = None
    try:
        if r.status_code == 401:
            return fail("unauthorized (wrong API key)")
        if r.status_code == 404:
            return fail("artifact not found on the service (deleted, or the service restarted)")
        if r.status_code != 200:
            return fail(f"HTTP {r.status_code}")
        fd, tmp_zip = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        size = 0
        with open(tmp_zip, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    return fail("download is larger than the allowed size")
                f.write(chunk)
        os.makedirs(root, exist_ok=True)
        shutil.rmtree(target, ignore_errors=True)
        try:
            safe_extract(tmp_zip, target, max_bytes)
        except (ValueError, zipfile.BadZipFile) as e:
            shutil.rmtree(target, ignore_errors=True)
            return fail(f"bad archive: {e}")
        if not verify_artifact_folder(target, receipt, trusted_public_key):
            shutil.rmtree(target, ignore_errors=True)
            return fail("downloaded weights do not match the signed artifact_sha256")
        return {"status": "OK", "path": target, "bytes": size,
                "artifact_sha256": receipt["artifact_sha256"]}
    finally:
        r.close()
        if tmp_zip and os.path.exists(tmp_zip):
            os.remove(tmp_zip)
