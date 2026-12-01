"""A small stand-in for the Quantize-as-a-Tool HTTP service, for client-side tests.

It signs responses with a real Ed25519 key exactly like the service does, and has
switches to misbehave (corrupt weights, evil archives, missing artifacts, tampered
reports), so the client's checks can be tested without a GPU.
"""
import base64
import datetime
import io
import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from budget_planner import plan_from_memory
from tests.sample_data import SAMPLE_MEMORY
from verify_report import folder_sha256

API_KEY = "fake-api-key-0123456789"


def b64(raw):
    return base64.b64encode(raw).decode()


class FakeService:
    def __init__(self):
        self.private = Ed25519PrivateKey.generate()
        self.public = b64(self.private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw))
        self.artifact_id = "org_model_8.0"
        self.model_id = "org/model"
        self.root = tempfile.mkdtemp()
        self.folder = os.path.join(self.root, self.artifact_id)
        os.makedirs(self.folder)
        with open(os.path.join(self.folder, "model.safetensors"), "wb") as f:
            f.write(os.urandom(300_000))
        with open(os.path.join(self.folder, "config.json"), "w") as f:
            json.dump({"model_type": "test"}, f)
        with open(os.path.join(self.folder, "tokenizer.json"), "w") as f:
            f.write("{}")
        self.sha = folder_sha256(self.folder)
        self.corrupt = self.evil_zip = self.missing = False
        self.tamper_plan = self.tamper_result = False
        self.requests = []
        self.bodies = []
        self.server = None

    # ---- signing, as the real service does it ----
    def sign(self, body):
        body = dict(body)
        body["signed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        msg = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        body["signature"] = {"alg": "ed25519", "public_key": self.public,
                             "value": b64(self.private.sign(msg))}
        return body

    def result(self):
        res = self.sign({
            "status": "SUCCESS", "model_id": self.model_id, "budget_pct": 8.0, "bits_requested": "auto",
            "fp16_size_gb": 1.0, "winner": "int8",
            "winner_stats": {"ppl_increase_pct": 0.9, "size_gb": 0.63},
            "attempts": [{"config": "int8", "ppl_increase_pct": 0.9, "size_gb": 0.63,
                          "source": "memory", "verdict": "PASS"}],
            "artifact_dir": self.folder, "artifact_id": self.artifact_id,
            "artifact_sha256": self.sha})
        if self.tamper_result:
            res["winner_stats"]["size_gb"] = 0.1
        return res

    def plan(self, req):
        res = self.sign(plan_from_memory(SAMPLE_MEMORY, req.get("accuracy_budget_pct", 10.0),
                                         req.get("max_size_gb"), req.get("model_ids"),
                                         req.get("engines") or ("bitsandbytes",)))
        if self.tamper_plan and res["recommended"]:
            res["recommended"]["size_gb"] = 0.01
        return res

    def archive(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for name in sorted(os.listdir(self.folder)):
                with open(os.path.join(self.folder, name), "rb") as f:
                    data = f.read()
                if self.corrupt and name.endswith(".safetensors"):
                    data = bytes([data[0] ^ 0xFF]) + data[1:]
                z.writestr(name, data)
            if self.evil_zip:
                z.writestr("../evil.txt", b"pwned")
        return buf.getvalue()

    # ---- HTTP plumbing ----
    def start(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, obj=None, raw=None, ctype="application/json"):
                body = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def authed(self):
                return self.headers.get("X-API-Key") == API_KEY

            def handle_any(self, method):
                service.requests.append((method, self.path))
                length = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(length) or b"{}") if length else {}
                service.bodies.append((self.path, req))
                path = self.path
                if path == "/health":
                    return self.reply(200, {"ok": True})
                if path == "/public-key":
                    return self.reply(200, {"alg": "ed25519", "public_key": service.public})
                if not self.authed():
                    return self.reply(401, {"status": "UNAUTHORIZED"})
                if path == "/plan":
                    return self.reply(200, service.plan(req))
                if path == "/quantize":
                    return self.reply(200, service.result())
                if path == "/jobs" and method == "POST":
                    return self.reply(200, {"job_id": "job1", "status": "QUEUED"})
                if path.startswith("/jobs/"):
                    if path == "/jobs/job1":
                        return self.reply(200, {"status": "DONE", "model_id": service.model_id,
                                               "result": service.result()})
                    return self.reply(404, {"status": "NOT_FOUND"})
                m = re.match(r"^/artifacts/([^/]+)$", path)
                if m:
                    if service.missing or m.group(1) != service.artifact_id:
                        return self.reply(404, {"status": "NOT_FOUND"})
                    return self.reply(200, raw=service.archive(), ctype="application/zip")
                return self.reply(404, {"status": "NOT_FOUND"})

            def do_GET(self):
                self.handle_any("GET")

            def do_POST(self):
                self.handle_any("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        return self

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        shutil.rmtree(self.root, ignore_errors=True)
