"""Client side: safe extraction, verified download, and the MCP tools (no MCP install needed)."""
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
import zipfile
from unittest import mock

import tests  # noqa: F401
from agent_client import download_artifact, safe_extract, slim_plan
from tests.fake_service import API_KEY, FakeService
from verify_report import folder_sha256, verify_artifact_folder, verify_report

# Import mcp_server against a stand-in FastMCP so the tests do not depend on the mcp package.
_NAMES = ("mcp", "mcp.server", "mcp.server.fastmcp")
_saved = {n: sys.modules.get(n) for n in _NAMES}


class _FakeMCP:
    def __init__(self, name):
        self.name = name

    def tool(self):
        return lambda f: f

    def run(self):
        pass


for _n in _NAMES:
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["mcp.server.fastmcp"].FastMCP = _FakeMCP
import mcp_server  # noqa: E402

for _n, _m in _saved.items():
    if _m is None:
        sys.modules.pop(_n, None)
    else:
        sys.modules[_n] = _m


def make_zip(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in entries.items():
            z.writestr(name, data)


class SlimPlan(unittest.TestCase):
    def test_keeps_the_useful_fields_and_adds_verification(self):
        plan = {"status": "PLAN", "budget_pct": 8.0, "max_size_gb": 1.0, "size_basis": "x",
                "recommended": None, "fits": [], "rejected": [], "signature": {"value": "..."},
                "signed_at": "now", "source": "measurement_cache"}
        out = slim_plan(plan, True)
        self.assertEqual(out["signature_verified"], True)
        self.assertNotIn("signature", out)
        self.assertNotIn("source", out)
        self.assertIsNone(slim_plan(plan)["signature_verified"])


class SafeExtract(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.zip = os.path.join(self.dir, "a.zip")
        self.dest = os.path.join(self.dir, "out")

    def test_flat_archive_is_extracted(self):
        make_zip(self.zip, {"a.bin": b"123", "config.json": b"{}"})
        safe_extract(self.zip, self.dest)
        self.assertEqual(sorted(os.listdir(self.dest)), ["a.bin", "config.json"])
        with open(os.path.join(self.dest, "a.bin"), "rb") as f:
            self.assertEqual(f.read(), b"123")

    def test_unsafe_names_are_refused_and_nothing_escapes(self):
        for name in ("../evil.txt", "/abs.txt", "sub/file.txt", "a\\b.txt", "C:evil.txt", "..", "d/"):
            make_zip(self.zip, {name: b"x"})
            with self.assertRaises(ValueError, msg=name):
                safe_extract(self.zip, self.dest)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "evil.txt")))
        self.assertFalse(os.path.exists("/abs.txt"))

    def test_size_cap(self):
        make_zip(self.zip, {"big.bin": b"x" * 3000})
        with self.assertRaises(ValueError):
            safe_extract(self.zip, self.dest, max_bytes=1000)

    def test_not_a_zip(self):
        with open(self.zip, "wb") as f:
            f.write(b"this is not a zip")
        with self.assertRaises(zipfile.BadZipFile):
            safe_extract(self.zip, self.dest)


class FolderVerification(unittest.TestCase):
    def setUp(self):
        self.fs = FakeService().start()
        self.addCleanup(self.fs.stop)
        self.receipt = self.fs.result()

    def test_matching_folder_passes(self):
        self.assertTrue(verify_artifact_folder(self.fs.folder, self.receipt, self.fs.public))

    def test_one_flipped_byte_fails(self):
        path = os.path.join(self.fs.folder, "model.safetensors")
        with open(path, "r+b") as f:
            first = f.read(1)
            f.seek(0)
            f.write(bytes([first[0] ^ 1]))
        self.assertFalse(verify_artifact_folder(self.fs.folder, self.receipt, self.fs.public))

    def test_folder_without_weights_fails(self):
        empty = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, empty, True)
        self.assertFalse(verify_artifact_folder(empty, self.receipt, self.fs.public))
        self.assertFalse(verify_artifact_folder("/definitely/not/here", self.receipt, self.fs.public))

    def test_bad_receipt_fails_even_with_matching_weights(self):
        self.receipt["artifact_sha256"] = "0" * 64                  # edited after signing
        self.assertFalse(verify_artifact_folder(self.fs.folder, self.receipt, self.fs.public))


class DownloadArtifact(unittest.TestCase):
    def setUp(self):
        self.fs = FakeService().start()
        self.addCleanup(self.fs.stop)
        self.dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dest, True)

    def get(self, receipt=None, key=API_KEY, trusted=None, **kw):
        return download_artifact(self.fs.url, key, receipt or self.fs.result(),
                                 trusted or self.fs.public, self.dest, **kw)

    def downloads(self):
        return [r for r in self.fs.requests if r[1].startswith("/artifacts/")]

    def test_success(self):
        out = self.get()
        self.assertEqual(out["status"], "OK", out)
        self.assertEqual(out["path"], os.path.join(self.dest, "org_model_8.0"))
        self.assertEqual(folder_sha256(out["path"]), self.fs.sha)
        self.assertEqual(sorted(os.listdir(out["path"])),
                         ["config.json", "model.safetensors", "tokenizer.json"])

    def test_signature_is_checked_before_any_download(self):
        other = FakeService()
        self.addCleanup(other.stop)
        self.assertEqual(self.get(trusted=other.public)["status"], "FAILED")
        tampered = self.fs.result()
        tampered["artifact_sha256"] = "0" * 64
        self.assertEqual(self.get(receipt=tampered)["status"], "FAILED")
        unsigned = {k: v for k, v in self.fs.result().items() if k != "signature"}
        self.assertEqual(self.get(receipt=unsigned)["status"], "FAILED")
        self.assertEqual(self.downloads(), [], "downloaded before trusting the receipt")

    def test_non_success_receipt_is_refused(self):
        receipt = self.fs.sign({"status": "NO_CONFIG_MET_BUDGET", "model_id": "org/model"})
        out = self.get(receipt=receipt)
        self.assertEqual(out["status"], "FAILED")
        self.assertEqual(self.downloads(), [])

    def test_a_signed_but_malicious_artifact_id_is_refused(self):
        for bad in ("../outside", "a/b", "", None, 5):
            receipt = self.fs.sign({"status": "SUCCESS", "artifact_id": bad, "artifact_sha256": self.fs.sha})
            self.assertEqual(self.get(receipt=receipt)["status"], "FAILED", repr(bad))
        self.assertEqual(self.downloads(), [])

    def test_corrupted_weights_are_rejected_and_removed(self):
        self.fs.corrupt = True
        out = self.get()
        self.assertEqual(out["status"], "FAILED")
        self.assertIn("do not match", out["reason"])
        self.assertFalse(os.path.exists(os.path.join(self.dest, "org_model_8.0")))

    def test_evil_archive_is_rejected_and_nothing_escapes(self):
        self.fs.evil_zip = True
        out = self.get()
        self.assertEqual(out["status"], "FAILED")
        self.assertIn("bad archive", out["reason"])
        self.assertFalse(os.path.exists(os.path.join(self.dest, "evil.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.dest, "org_model_8.0")))

    def test_missing_artifact_and_wrong_key(self):
        self.fs.missing = True
        self.assertIn("not found", self.get()["reason"])
        self.fs.missing = False
        self.assertIn("unauthorized", self.get(key="wrong")["reason"])

    def test_size_cap(self):
        out = self.get(max_bytes=1000)
        self.assertEqual(out["status"], "FAILED")
        self.assertFalse(os.path.exists(os.path.join(self.dest, "org_model_8.0")))

    def test_unreachable_service(self):
        out = download_artifact("http://127.0.0.1:9", API_KEY, self.fs.result(), self.fs.public,
                                self.dest, timeout=2)
        self.assertEqual(out["status"], "FAILED")
        self.assertIn("unreachable", out["reason"])

    def test_a_previous_download_is_replaced(self):
        target = os.path.join(self.dest, "org_model_8.0")
        os.makedirs(target)
        with open(os.path.join(target, "stale.txt"), "w") as f:
            f.write("old")
        self.assertEqual(self.get()["status"], "OK")
        self.assertNotIn("stale.txt", os.listdir(target))


class McpTools(unittest.TestCase):
    def setUp(self):
        self.fs = FakeService().start()
        self.addCleanup(self.fs.stop)
        self.dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dest, True)
        mcp_server.RECEIPTS.clear()
        for name, value in (("URL", self.fs.url), ("KEY", API_KEY), ("PINNED_KEY", self.fs.public),
                            ("DOWNLOAD_DIR", self.dest)):
            patcher = mock.patch.object(mcp_server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_plan_models_matches_the_demo(self):
        out = mcp_server.plan_models(8.0, 1.0)
        self.assertEqual(out["status"], "PLAN")
        self.assertTrue(out["signature_verified"])
        self.assertEqual(out["key_source"], "pinned")
        self.assertEqual(out["recommended"]["model_id"], "Qwen/Qwen2.5-0.5B")
        self.assertEqual(out["recommended"]["config"], "int8")
        self.assertEqual([f["model_id"] for f in out["fits"]],
                         ["Qwen/Qwen2.5-0.5B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "allenai/OLMo-1B-hf"])
        reasons = {r["model_id"]: r["reason"] for r in out["rejected"]}
        self.assertEqual(reasons["microsoft/phi-2"], "too_big")
        self.assertNotIn("signature", out)

    def test_plan_models_passes_its_arguments(self):
        out = mcp_server.plan_models(20.0, None, ["Qwen/Qwen2.5-0.5B"])
        self.assertEqual([f["model_id"] for f in out["fits"]], ["Qwen/Qwen2.5-0.5B"])
        self.assertEqual(out["fits"][0]["config"], "nf4+double_quant")

    def test_plan_signature_is_checked(self):
        with mock.patch.object(mcp_server, "PINNED_KEY", FakeService().public):
            self.assertFalse(mcp_server.plan_models(8.0, 1.0)["signature_verified"])
        self.fs.tamper_plan = True
        self.assertFalse(mcp_server.plan_models(8.0, 1.0)["signature_verified"])

    def test_unpinned_key_is_taken_from_the_service_and_labelled(self):
        with mock.patch.object(mcp_server, "PINNED_KEY", ""):
            out = mcp_server.plan_models(8.0, 1.0)
        self.assertTrue(out["signature_verified"])
        self.assertIn("not pinned", out["key_source"])

    def test_errors_are_returned_not_raised(self):
        with mock.patch.object(mcp_server, "URL", ""):
            self.assertEqual(mcp_server.plan_models()["status"], "ERROR")
        with mock.patch.object(mcp_server, "KEY", "wrong"):
            self.assertEqual(mcp_server.plan_models()["status"], "UNAUTHORIZED")
        with mock.patch.object(mcp_server, "URL", "http://127.0.0.1:9"):
            self.assertEqual(mcp_server.service_health()["status"], "ERROR")
        self.assertEqual(mcp_server.get_quantize_job("nope")["status"], "NOT_FOUND")

    def test_job_result_is_verified_slimmed_and_remembered(self):
        out = mcp_server.get_quantize_job("job1")
        res = out["result"]
        self.assertEqual(out["status"], "DONE")
        self.assertTrue(res["signature_verified"])
        self.assertEqual(res["artifact_id"], "org_model_8.0")
        self.assertNotIn("artifact_dir", res)           # server paths are not leaked to the agent
        self.assertNotIn("signature", res)
        self.assertIn("org_model_8.0", mcp_server.RECEIPTS)

    def test_tampered_result_is_flagged(self):
        self.fs.tamper_result = True
        res = mcp_server.get_quantize_job("job1")["result"]
        self.assertFalse(res["signature_verified"])

    def test_download_end_to_end(self):
        mcp_server.get_quantize_job("job1")
        out = mcp_server.download_artifact("org_model_8.0")
        self.assertEqual(out["status"], "OK", out)
        self.assertTrue(out["path"].startswith(self.dest))
        self.assertEqual(folder_sha256(out["path"]), self.fs.sha)
        self.assertEqual(out["key_source"], "pinned")

    def test_download_needs_a_receipt_from_this_session(self):
        out = mcp_server.download_artifact("org_model_8.0")
        self.assertEqual(out["status"], "ERROR")
        self.assertEqual(self.fs.requests.count(("GET", "/artifacts/org_model_8.0")), 0)

    def test_download_rejects_corrupted_weights(self):
        mcp_server.quantize_model("org/model", 8.0)
        self.fs.corrupt = True
        out = mcp_server.download_artifact("org_model_8.0")
        self.assertEqual(out["status"], "FAILED")
        self.assertFalse(os.path.exists(os.path.join(self.dest, "org_model_8.0")))

    def test_engine_choice_is_forwarded(self):
        mcp_server.submit_quantize_job("org/model", 8.0)
        mcp_server.submit_quantize_job("org/model", 8.0, "auto", "gguf")
        mcp_server.quantize_model("org/model", 8.0, "auto", "gguf")
        bodies = [(path, body["engine"]) for path, body in self.fs.bodies if path in ("/jobs", "/quantize")]
        self.assertEqual(bodies, [("/jobs", "bitsandbytes"), ("/jobs", "gguf"), ("/quantize", "gguf")])

    def test_plan_models_forwards_the_engines(self):
        out = mcp_server.plan_models(8.0, 1.0, None, ["bitsandbytes", "gguf"])
        body = [b for path, b in self.fs.bodies if path == "/plan"][-1]
        self.assertEqual(body["engines"], ["bitsandbytes", "gguf"])
        self.assertEqual(out["engines"], ["bitsandbytes", "gguf"])
        self.assertTrue(out["signature_verified"])
        self.assertIn("gguf", {r["engine"] for r in out["rejected"]})

    def test_the_agent_cannot_choose_where_files_go(self):
        mcp_server.get_quantize_job("job1")
        out = mcp_server.download_artifact("../../etc")      # not a remembered id
        self.assertEqual(out["status"], "ERROR")


class DemoAgent(unittest.TestCase):
    """Runs demo_agent.py as a subprocess against the fake service."""

    def run_demo(self, fs, dest):
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, QUANTIZE_URL=fs.url, QUANTIZE_API_KEY=API_KEY,
                   TRUSTED_PUBLIC_KEY=fs.public, DOWNLOAD_DIR=dest, BUDGET_PCT="8", MAX_SIZE_GB="1.0")
        return subprocess.run([sys.executable, os.path.join(root, "demo_agent.py")], env=env, cwd=root,
                              capture_output=True, text=True, timeout=120)

    def setUp(self):
        self.fs = FakeService().start()
        self.fs.model_id = "Qwen/Qwen2.5-0.5B"
        self.addCleanup(self.fs.stop)
        self.dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dest, True)

    def test_full_run(self):
        r = self.run_demo(self.fs, self.dest)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        self.assertIn("Choice: Qwen/Qwen2.5-0.5B as int8", out)
        self.assertIn("DECISION: deploy Qwen/Qwen2.5-0.5B", out)
        self.assertIn("accepted? False", out)
        self.assertIn("caught? True", out)
        self.assertIn("weights verify again? True", out)
        self.assertEqual(out.count("[x]"), 7)
        self.assertEqual(folder_sha256(os.path.join(self.dest, "org_model_8.0")), self.fs.sha)

    def test_stops_when_the_download_is_corrupted(self):
        self.fs.corrupt = True
        r = self.run_demo(self.fs, self.dest)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("download failed", r.stdout)
        self.assertNotIn("caught?", r.stdout)

    def test_stops_when_the_receipt_is_tampered(self):
        self.fs.tamper_result = True
        r = self.run_demo(self.fs, self.dest)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("receipt failed a check", r.stdout)
        self.assertEqual([x for x in self.fs.requests if x[1].startswith("/artifacts/")], [])


if __name__ == "__main__":
    unittest.main()
