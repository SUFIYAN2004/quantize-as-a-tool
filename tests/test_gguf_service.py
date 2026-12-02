"""The GGUF engine inside the service: routing, limits, signed receipts, the plan and the hash."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import tests  # noqa: F401
import gguf_engine
import quantize_service as qs
from agent_client import download_artifact
from tests.fake_service import API_KEY, FakeService
from tests.test_gguf_engine import PlannerEngines, FakeTools, Mem
from verify_report import folder_sha256 as client_sha, verify_artifact_folder, verify_report

SAFE = {"model_id": "org/model", "params_millions": 500.0, "flags": [], "safe_to_proceed": True}


def gguf_result(out_dir):
    return {"status": "SUCCESS", "model_id": "org/model", "engine": "gguf", "winner": "Q4_K_M",
            "winner_stats": {"ppl_increase_pct": 3.0, "size_gb": 0.398}, "attempts": [],
            "artifact_dir": out_dir, "artifact_sha256": "ab" * 32, "hash_scope": gguf_engine.HASH_SCOPE}


class Routing(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.report = dict(SAFE)
        self.fetches = []

        def fetch(model_id):
            self.fetches.append(model_id)
            return dict(self.report)
        for target, value in (("ARTIFACT_ROOT", self.root), ("fetch_model_report", fetch)):
            patcher = mock.patch.object(qs, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def req(self, **kw):
        return qs.Req(model_id="org/model", accuracy_budget_pct=10.0, **kw)

    def test_unknown_engine_is_refused_before_anything_else(self):
        out = qs.quantize_endpoint(self.req(engine="tflite"))
        self.assertEqual(out["status"], "REFUSED")
        self.assertIn("UNKNOWN_ENGINE", out["flags"][0])
        self.assertEqual(self.fetches, [])

    def test_gguf_is_routed_signed_and_labelled(self):
        seen = []

        def fake(model_id, budget, out_dir):
            seen.append((model_id, budget, out_dir))
            return gguf_result(out_dir)
        with mock.patch.object(qs, "_quantize_gguf", fake), \
                mock.patch.object(qs, "quantize_smart", side_effect=AssertionError("wrong engine")):
            out = qs.quantize_endpoint(self.req(engine="gguf"))
        self.assertEqual([(m, b, os.path.normpath(d)) for m, b, d in seen],
                         [("org/model", 10.0, os.path.normpath(os.path.join(self.root, "org_model_10.0_gguf")))])
        self.assertEqual(out["engine"], "gguf")
        self.assertEqual(out["artifact_id"], "org_model_10.0_gguf")
        self.assertTrue(verify_report(out, qs._PUB_B64))

    def test_engine_name_is_case_insensitive(self):
        with mock.patch.object(qs, "_quantize_gguf", lambda m, b, d: gguf_result(d)):
            self.assertEqual(qs.quantize_endpoint(self.req(engine="GGUF"))["engine"], "gguf")

    def test_bitsandbytes_stays_the_default_and_is_labelled(self):
        def fake(model_id, budget, bits, out_dir):
            return {"status": "SUCCESS", "model_id": model_id, "winner": "int8", "attempts": [],
                    "artifact_dir": out_dir, "artifact_sha256": "cd" * 32}
        with mock.patch.object(qs, "quantize_smart", fake), \
                mock.patch.object(qs, "_quantize_gguf", side_effect=AssertionError("wrong engine")):
            out = qs.quantize_endpoint(self.req())
        self.assertEqual(out["engine"], "bitsandbytes")
        self.assertEqual(out["artifact_id"], "org_model_10.0")
        self.assertEqual(out["hash_scope"], gguf_engine.HASH_SCOPE)
        self.assertTrue(verify_report(out, qs._PUB_B64))

    def test_gguf_has_its_own_size_cap(self):
        self.report["params_millions"] = 2500.0
        with mock.patch.object(qs, "_quantize_gguf", lambda m, b, d: gguf_result(d)):
            refused = qs.quantize_endpoint(self.req(engine="gguf"))
        self.assertEqual(refused["status"], "REFUSED")
        self.assertIn("TOO_LARGE_FOR_GGUF", refused["flags"][0])
        with mock.patch.object(qs, "quantize_smart", lambda m, b, bits, d: {"status": "SUCCESS", "attempts": []}):
            self.assertEqual(qs.quantize_endpoint(self.req())["status"], "SUCCESS")   # fine for bitsandbytes

    def test_size_cap_boundary_and_override(self):
        self.report["params_millions"] = 2000.0
        with mock.patch.object(qs, "_quantize_gguf", lambda m, b, d: gguf_result(d)):
            self.assertEqual(qs.quantize_endpoint(self.req(engine="gguf"))["status"], "SUCCESS")
            with mock.patch.dict(os.environ, {"GGUF_MAX_PARAMS_M": "1000"}):
                self.assertEqual(qs.quantize_endpoint(self.req(engine="gguf"))["status"], "REFUSED")

    def test_safety_refusals_still_apply_to_gguf(self):
        self.report.update({"safe_to_proceed": False, "flags": ["REMOTE_CODE: needs trust_remote_code"]})
        with mock.patch.object(qs, "_quantize_gguf", side_effect=AssertionError("must not run")):
            out = qs.quantize_endpoint(self.req(engine="gguf"))
        self.assertEqual(out["status"], "REFUSED")

    def test_engine_problems_are_returned_not_raised_and_not_signed(self):
        for error, status in ((gguf_engine.EngineUnavailable("llama.cpp is not built"), "ENGINE_UNAVAILABLE"),
                              (gguf_engine.EngineError("conversion failed"), "ENGINE_FAILED")):
            with mock.patch.object(qs, "_quantize_gguf", side_effect=error):
                out = qs.quantize_endpoint(self.req(engine="gguf"))
            self.assertEqual(out["status"], status)
            self.assertIn(str(error), out["detail"])
            self.assertNotIn("signature", out)


class EngineThroughTheService(unittest.TestCase):
    """The real engine logic with fake llama.cpp tools, called the way the service calls it."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.mem = Mem()
        self.tools = FakeTools(self.root, sizes={"f16": 2_000_000, "Q3_K_M": 600_000, "Q4_K_M": 800_000,
                                                 "Q5_K_M": 900_000, "Q8_0": 1_500_000})
        self.tools.check = lambda: None
        self.tools.work_root = os.path.join(self.root, "work")
        self.out = os.path.join(self.root, "artifacts", "org_model_10.0_gguf")
        for target, value in (("mem_load", self.mem.load), ("mem_save", self.mem.save),
                              ("_wiki_text_file", lambda root: "/text")):
            patcher = mock.patch.object(qs, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(gguf_engine, "LlamaCpp", lambda: self.tools)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_hash_in_the_receipt_covers_the_gguf_file(self):
        res = qs._quantize_gguf("org/model", 10.0, self.out)
        self.assertEqual(res["winner"], "Q4_K_M")
        self.assertEqual(res["artifact_sha256"], qs.folder_sha256(self.out))
        self.assertEqual(res["artifact_sha256"], client_sha(self.out))
        with open(os.path.join(self.out, os.listdir(self.out)[0]), "r+b") as f:
            f.write(b"x")
        self.assertNotEqual(qs.folder_sha256(self.out), res["artifact_sha256"])

    def test_chunks_come_from_the_environment(self):
        with mock.patch.dict(os.environ, {"GGUF_CHUNKS": "7"}):
            qs._quantize_gguf("org/model", 10.0, self.out)
        self.assertEqual({c[2] for c in self.tools.calls if c[0] == "ppl"}, {7})

    def test_missing_llama_cpp_is_reported(self):
        def unavailable():
            raise gguf_engine.EngineUnavailable("llama.cpp is not built here")
        self.tools.check = unavailable
        with self.assertRaises(gguf_engine.EngineUnavailable):
            qs._quantize_gguf("org/model", 10.0, self.out)


class PlanEndpoint(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(qs, "mem_load", lambda: PlannerEngines.MEM)
        patcher.start()
        self.addCleanup(patcher.stop)

    def plan(self, **kw):
        return qs.plan_endpoint(qs.PlanReq(accuracy_budget_pct=10.0, **kw))

    def test_default_is_bitsandbytes_only_and_signed(self):
        out = self.plan()
        self.assertEqual(out["engines"], ["bitsandbytes"])
        self.assertTrue(verify_report(out, qs._PUB_B64))

    def test_both_engines(self):
        out = self.plan(engines=["bitsandbytes", "gguf"], model_ids=["org/a"])
        self.assertEqual({f["engine"] for f in out["fits"]}, {"bitsandbytes", "gguf"})
        self.assertEqual(out["smallest"]["engine"], "gguf")
        self.assertTrue(verify_report(out, qs._PUB_B64))

    def test_engine_names_are_case_insensitive(self):
        self.assertEqual(self.plan(engines=["GGUF"])["engines"], ["gguf"])

    def test_unknown_engine_is_a_400(self):
        resp = self.plan(engines=["tflite"])
        self.assertEqual(resp.status_code, 400)


class HashScope(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, name, data):
        with open(os.path.join(self.dir, name), "wb") as f:
            f.write(data)

    def test_service_and_verifier_hash_the_same_files(self):
        self.write("a.safetensors", b"aaa")
        self.write("b.gguf", b"bbb")
        self.write("c.json", b"{}")
        self.assertEqual(qs.folder_sha256(self.dir), client_sha(self.dir))
        before = client_sha(self.dir)
        self.write("c.json", b'{"changed": true}')          # not weights: not covered
        self.assertEqual(client_sha(self.dir), before)
        self.write("b.gguf", b"BBB")                          # weights: covered
        self.assertNotEqual(client_sha(self.dir), before)
        self.assertEqual(qs.folder_sha256(self.dir), client_sha(self.dir))

    def test_gguf_only_artifact_verifies_and_downloads(self):
        fs = FakeService().start()
        self.addCleanup(fs.stop)
        os.remove(os.path.join(fs.folder, "model.safetensors"))
        with open(os.path.join(fs.folder, "org_model-Q4_K_M.gguf"), "wb") as f:
            f.write(os.urandom(5000))
        fs.sha = client_sha(fs.folder)
        receipt = fs.result()
        self.assertTrue(verify_artifact_folder(fs.folder, receipt, fs.public))
        out = download_artifact(fs.url, API_KEY, receipt, fs.public, self.dir)
        self.assertEqual(out["status"], "OK", out)
        gguf = os.path.join(out["path"], "org_model-Q4_K_M.gguf")
        self.assertTrue(os.path.exists(gguf))
        with open(gguf, "r+b") as f:
            f.write(b"\x00\x01")
        self.assertFalse(verify_artifact_folder(out["path"], receipt, fs.public))


if __name__ == "__main__":
    unittest.main()
