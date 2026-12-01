"""The GGUF engine: the ladder logic with fake tools, and the llama.cpp wrapper with a fake runner."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import tests  # noqa: F401
from budget_planner import plan_from_memory
from gguf_engine import (GGUF_LADDER, HASH_SCOPE, EngineError, EngineUnavailable, LlamaCpp, parse_ppl,
                         quantize_gguf, safe_name)


def sparse(path, size):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


class Mem:
    def __init__(self, data=None):
        self.data = data if data is not None else {}
        self.saves = 0

    def load(self):
        return self.data

    def save(self, m):
        self.data = m
        self.saves += 1


class FakeTools:
    """Stands in for LlamaCpp: deterministic sizes and perplexities, and a log of what was asked."""

    def __init__(self, root, ppls=None, sizes=None, base=10.0):
        self.root, self.base = root, base
        self.ppls = ppls or {"Q3_K_M": 11.5, "Q4_K_M": 10.4, "Q5_K_M": 10.2, "Q8_0": 10.0}
        self.sizes = sizes or {"f16": 994_000_000, "Q3_K_M": 355_000_000, "Q4_K_M": 398_000_000,
                               "Q5_K_M": 420_000_000, "Q8_0": 531_000_000}
        self.kind, self.calls, self.fail_ppl = {}, [], set()

    def work_dir(self, model_id):
        return os.path.join(self.root, "work")

    def convert(self, model_id):
        self.calls.append(("convert",))
        path = os.path.join(self.work_dir(model_id), "model-f16.gguf")
        sparse(path, self.sizes["f16"])
        return path

    def quantize(self, src, dst, qtype):
        self.calls.append(("quantize", qtype))
        sparse(dst, self.sizes[qtype])
        self.kind[dst] = qtype
        return dst

    def perplexity(self, path, text_file, chunks):
        kind = self.kind.get(path, "f16")
        self.calls.append(("ppl", kind, chunks))
        if kind in self.fail_ppl:
            return None
        return self.base if kind == "f16" else self.ppls[kind]


def fake_hash(folder):
    return "hash:" + ",".join(sorted(os.listdir(folder)))


class LadderLogic(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.out = os.path.join(self.root, "artifacts", "org_model_10.0_gguf")
        self.mem = Mem()
        self.tools = FakeTools(self.root)

    def run_it(self, budget=10.0, **kw):
        return quantize_gguf("org/model", budget, self.out, kw.pop("tools", self.tools), self.mem.load,
                             self.mem.save, "/text", kw.pop("hash_folder", fake_hash), **kw)

    def test_smallest_type_within_budget_wins(self):
        res = self.run_it(10.0)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["engine"], "gguf")
        self.assertEqual(res["winner"], "Q4_K_M")
        self.assertEqual(res["winner_stats"], {"ppl_increase_pct": 4.0, "size_gb": 0.398})
        self.assertEqual([(a["config"], a["verdict"], a["source"]) for a in res["attempts"]],
                         [("Q3_K_M", "FAIL", "measured"), ("Q4_K_M", "PASS", "measured")])
        self.assertEqual(res["hash_scope"], HASH_SCOPE)
        self.assertEqual(res["fp16_size_gb"], 0.994)

    def test_order_of_work_and_single_conversion(self):
        self.run_it(10.0)
        self.assertEqual(self.tools.calls, [
            ("convert",), ("ppl", "f16", 24),
            ("quantize", "Q3_K_M"), ("ppl", "Q3_K_M", 24),
            ("quantize", "Q4_K_M"), ("ppl", "Q4_K_M", 24)])

    def test_artifact_is_one_gguf_file_covered_by_the_hash(self):
        res = self.run_it(10.0)
        self.assertEqual(os.listdir(self.out), ["org_model-Q4_K_M.gguf"])
        self.assertEqual(res["artifact_dir"], self.out)
        self.assertEqual(res["artifact_sha256"], "hash:org_model-Q4_K_M.gguf")
        leftovers = [n for n in os.listdir(self.tools.work_dir("org/model")) if n.startswith("candidate-")]
        self.assertEqual(leftovers, [], "rejected and winning candidates must not be left in the work folder")

    def test_measurements_are_stored_under_their_own_key(self):
        self.mem.data = {"org/model": {"fp16_ppl": 17.0, "fp16_gb": 1.0,
                                       "configs": {"int8": {"ppl_increase_pct": 0.9, "size_gb": 0.6}}}}
        self.run_it(10.0)
        entry = self.mem.data["org/model"]
        self.assertEqual(entry["configs"], {"int8": {"ppl_increase_pct": 0.9, "size_gb": 0.6}})
        self.assertEqual(entry["fp16_ppl"], 17.0)
        self.assertEqual(entry["gguf"]["f16_ppl"], 10.0)
        self.assertEqual(entry["gguf"]["chunks"], 24)
        self.assertEqual(set(entry["gguf"]["configs"]), {"Q3_K_M", "Q4_K_M"})
        self.assertGreaterEqual(self.mem.saves, 3)

    def test_no_type_within_budget(self):
        self.tools.ppls = {"Q3_K_M": 11.5, "Q4_K_M": 10.4, "Q5_K_M": 10.2, "Q8_0": 10.1}
        res = self.run_it(0.5)
        self.assertEqual(res["status"], "NO_CONFIG_MET_BUDGET")
        self.assertIsNone(res["winner"])
        self.assertIsNone(res["artifact_dir"])
        self.assertIsNone(res["artifact_sha256"])
        self.assertEqual(len(res["attempts"]), 4)
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual([n for n in os.listdir(self.tools.work_dir("org/model"))
                          if n.startswith("candidate-")], [])

    def test_cached_measurements_are_reused(self):
        self.mem.data = {"org/model": {"configs": {}, "gguf": {
            "f16_ppl": 10.0, "f16_gb": 0.994, "chunks": 24,
            "configs": {"Q3_K_M": {"ppl_increase_pct": 15.0, "size_gb": 0.355},
                        "Q4_K_M": {"ppl_increase_pct": 4.0, "size_gb": 0.398}}}}}
        res = self.run_it(10.0)
        self.assertEqual(res["winner"], "Q4_K_M")
        self.assertEqual([(a["config"], a["source"]) for a in res["attempts"]],
                         [("Q3_K_M", "memory"), ("Q4_K_M", "memory")])
        self.assertEqual(self.tools.calls, [("convert",), ("quantize", "Q4_K_M")],
                         "a known failure is skipped, a known pass is only re-created, nothing is re-measured")

    def test_new_measurements_follow_the_stored_baseline_settings(self):
        self.mem.data = {"org/model": {"configs": {}, "gguf": {"f16_ppl": 10.0, "f16_gb": 0.994,
                                                                 "chunks": 30, "configs": {}}}}
        self.run_it(10.0, chunks=24)
        chunk_args = {c[2] for c in self.tools.calls if c[0] == "ppl"}
        self.assertEqual(chunk_args, {30})

    def test_baseline_failure_raises_and_saves_nothing(self):
        self.tools.fail_ppl = {"f16"}
        with self.assertRaises(EngineError):
            self.run_it(10.0)
        self.assertEqual(self.mem.saves, 0)

    def test_failed_measurement_raises_and_cleans_up(self):
        self.tools.fail_ppl = {"Q3_K_M"}
        with self.assertRaises(EngineError):
            self.run_it(10.0)
        self.assertEqual([n for n in os.listdir(self.tools.work_dir("org/model"))
                          if n.startswith("candidate-")], [])

    def test_a_previous_artifact_is_replaced(self):
        sparse(os.path.join(self.out, "stale.gguf"), 10)
        self.run_it(10.0)
        self.assertEqual(os.listdir(self.out), ["org_model-Q4_K_M.gguf"])

    def test_custom_ladder(self):
        res = self.run_it(10.0, ladder=["Q8_0"])
        self.assertEqual(res["winner"], "Q8_0")
        self.assertEqual([a["config"] for a in res["attempts"]], ["Q8_0"])

    def test_default_ladder_is_smallest_first(self):
        self.assertEqual(GGUF_LADDER, ["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0"])
        sizes = [self.tools.sizes[t] for t in GGUF_LADDER]
        self.assertEqual(sizes, sorted(sizes))


class FakeRunner:
    """Replaces subprocess.run: records commands and creates the files llama.cpp would."""

    def __init__(self, ppl_text="Final estimate: PPL = 12.5 +/- 0.3", returncode=0, create=True):
        self.calls, self.ppl_text, self.returncode, self.create = [], ppl_text, returncode, create

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        assert os.path.isdir(kw["cwd"]), f"command started in a folder that does not exist: {kw['cwd']}"
        if "--outfile" in cmd and self.create and self.returncode == 0:
            sparse(cmd[cmd.index("--outfile") + 1], 1000)
        if os.path.basename(cmd[0]).startswith("llama-quantize") and self.create and self.returncode == 0:
            sparse(cmd[2], 500)
        out = self.ppl_text if os.path.basename(cmd[0]).startswith("llama-perplexity") else ""
        return subprocess.CompletedProcess(cmd, self.returncode, stdout="", stderr=out or "boom: failed")


class LlamaCppWrapper(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ("LLAMA_CPP_BIN", "LLAMA_CPP_CONVERT", "LLAMA_CPP_DIR", "GGUF_WORK_DIR", "GGUF_THREADS"):
            os.environ.pop(key, None)
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.llama = os.path.join(self.root, "llama.cpp")
        self.downloads = []
        self.runner = FakeRunner()
        self.tools = LlamaCpp(llama_dir=self.llama, work_root=os.path.join(self.root, "work"), threads=3,
                              runner=self.runner, downloader=self._download)

    def _download(self, model_id, local_dir):
        self.downloads.append((model_id, local_dir))
        os.makedirs(local_dir, exist_ok=True)
        with open(os.path.join(local_dir, "config.json"), "w") as f:
            f.write("{}")

    def install(self):
        for rel in ("build/bin/llama-quantize", "build/bin/llama-perplexity", "convert_hf_to_gguf.py"):
            sparse(os.path.join(self.llama, rel), 1)

    def test_check_names_what_is_missing(self):
        with self.assertRaises(EngineUnavailable) as ctx:
            self.tools.check()
        self.assertIn("llama-quantize", str(ctx.exception))
        self.assertIn("convert_hf_to_gguf.py", str(ctx.exception))
        self.install()
        self.tools.check()

    def test_convert_runs_the_converter_in_an_existing_folder(self):
        out = self.tools.convert("org/Model-1B")
        self.assertTrue(os.path.exists(out))
        self.assertTrue(out.endswith("model-f16.gguf"))
        self.assertEqual(self.downloads[0][0], "org/Model-1B")
        cmd, kw = self.runner.calls[0]
        self.assertEqual(cmd[0], sys.executable)
        self.assertTrue(cmd[1].endswith("convert_hf_to_gguf.py"))
        self.assertIn("--outtype", cmd)
        self.assertEqual(cmd[cmd.index("--outtype") + 1], "f16")
        self.assertIn(self.tools.bin, kw["env"]["LD_LIBRARY_PATH"])
        work = self.tools.work_dir("org/Model-1B")
        self.assertFalse(os.path.exists(os.path.join(work, "model-f16.part.gguf")))
        self.assertFalse(os.path.exists(os.path.join(work, "hf")), "the downloaded copy is deleted afterwards")

    def test_windows_release_layout(self):
        """A flat folder of .exe files and a converter script kept somewhere else."""
        flat = os.path.join(self.root, "llama win x64")
        converter = os.path.join(self.root, "src", "convert_hf_to_gguf.py")
        for path in (os.path.join(flat, "llama-quantize.exe"), os.path.join(flat, "llama-perplexity.exe"), converter):
            sparse(path, 1)
        tools = LlamaCpp(llama_dir=os.path.join(self.root, "not-there"), work_root=os.path.join(self.root, "work"),
                         runner=self.runner, downloader=self._download, bin_dir=flat, convert_script=converter)
        tools.check()
        self.assertTrue(tools.tool("llama-quantize").endswith("llama-quantize.exe"))
        tools.convert("org/m")
        self.assertEqual(self.runner.calls[0][0][1], converter)
        src = os.path.join(self.root, "src.gguf")
        sparse(src, 5)
        tools.quantize(src, os.path.join(self.root, "q.gguf"), "Q4_K_M")
        self.assertTrue(self.runner.calls[1][0][0].endswith("llama-quantize.exe"))

    def test_locations_can_come_from_the_environment(self):
        os.environ["LLAMA_CPP_BIN"] = os.path.join(self.root, "flat")
        os.environ["LLAMA_CPP_CONVERT"] = os.path.join(self.root, "elsewhere", "convert_hf_to_gguf.py")
        tools = LlamaCpp(llama_dir=self.llama)
        self.assertEqual(tools.bin, os.path.join(self.root, "flat"))
        self.assertEqual(tools.convert_script, os.path.join(self.root, "elsewhere", "convert_hf_to_gguf.py"))
        with self.assertRaises(EngineUnavailable) as ctx:
            tools.check()
        self.assertIn("elsewhere", str(ctx.exception))

    def test_tool_output_is_decoded_as_utf8(self):
        self.install()
        self.tools.convert("org/m")
        src = os.path.join(self.root, "src.gguf")
        sparse(src, 5)
        self.tools.quantize(src, os.path.join(self.root, "q.gguf"), "Q4_K_M")
        self.tools.perplexity(src, "/t", 2)
        for _, kw in self.runner.calls:
            self.assertEqual(kw["encoding"], "utf-8")
            self.assertEqual(kw["errors"], "replace")

    def test_convert_result_is_cached(self):
        self.tools.convert("org/m")
        self.tools.convert("org/m")
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(len(self.downloads), 1)

    def test_failed_conversion_leaves_no_finished_looking_file(self):
        self.tools._run = FakeRunner(returncode=1)
        with self.assertRaises(EngineError) as ctx:
            self.tools.convert("org/m")
        self.assertIn("conversion", str(ctx.exception))
        self.assertFalse(os.path.exists(os.path.join(self.tools.work_dir("org/m"), "model-f16.gguf")))

    def test_conversion_that_writes_nothing_is_an_error(self):
        self.tools._run = FakeRunner(create=False)
        with self.assertRaises(EngineError):
            self.tools.convert("org/m")

    def test_quantize_command(self):
        src = os.path.join(self.root, "src.gguf")
        sparse(src, 10)
        dst = os.path.join(self.root, "out", "x.gguf")
        self.assertEqual(self.tools.quantize(src, dst, "Q4_K_M"), dst)
        cmd, kw = self.runner.calls[0]
        self.assertEqual(cmd[1:], [src, dst, "Q4_K_M"])
        self.assertTrue(os.path.isdir(kw["cwd"]))

    def test_failed_quantize_is_an_error(self):
        self.tools._run = FakeRunner(returncode=2)
        with self.assertRaises(EngineError):
            self.tools.quantize("a", os.path.join(self.root, "b.gguf"), "Q4_K_M")

    def test_perplexity_command_and_parsing(self):
        path = os.path.join(self.root, "m.gguf")
        sparse(path, 10)
        self.assertEqual(self.tools.perplexity(path, "/text.raw", 24), 12.5)
        cmd, _ = self.runner.calls[0]
        self.assertEqual(cmd[cmd.index("-c") + 1], "512")
        self.assertEqual(cmd[cmd.index("--chunks") + 1], "24")
        self.assertEqual(cmd[cmd.index("-t") + 1], "3")
        self.assertEqual(cmd[cmd.index("-f") + 1], "/text.raw")

    def test_unparsable_perplexity_is_none(self):
        path = os.path.join(self.root, "m.gguf")
        sparse(path, 10)
        self.tools._run = FakeRunner(ppl_text="error: failed to load model")
        self.assertIsNone(self.tools.perplexity(path, "/t", 4))

    def test_model_ids_become_safe_folder_names(self):
        self.assertEqual(safe_name("org/Model-1B.v2"), "org_Model-1B.v2")
        self.assertEqual(safe_name("../../etc/x y"), ".._.._etc_x_y")
        self.assertNotIn("/", os.path.relpath(self.tools.work_dir("a/b"), self.tools.work_root))

    def test_parse_ppl(self):
        self.assertEqual(parse_ppl("[1]1.0\nFinal estimate: PPL = 13.2557 +/- 0.4"), 13.2557)
        self.assertIsNone(parse_ppl(""))
        self.assertIsNone(parse_ppl(None))


class PlannerEngines(unittest.TestCase):
    MEM = {
        "org/a": {"fp16_gb": 1.0,
                  "configs": {"nf4+double_quant": {"ppl_increase_pct": 12.0, "size_gb": 0.47},
                              "int8": {"ppl_increase_pct": 0.9, "size_gb": 0.63}},
                  "gguf": {"f16_gb": 0.994, "configs": {"Q3_K_M": {"ppl_increase_pct": 8.0, "size_gb": 0.355},
                                                        "Q4_K_M": {"ppl_increase_pct": 3.0, "size_gb": 0.398}}}},
        "org/b": {"configs": {"nf4+double_quant": {"ppl_increase_pct": 5.0, "size_gb": 0.75}}},
    }

    def test_default_is_bitsandbytes_only(self):
        plan = plan_from_memory(self.MEM, 10.0, None)
        self.assertEqual(plan["engines"], ["bitsandbytes"])
        self.assertEqual({f["engine"] for f in plan["fits"]}, {"bitsandbytes"})

    def test_gguf_only_uses_the_gguf_data_and_ladder(self):
        plan = plan_from_memory(self.MEM, 10.0, None, engines=["gguf"])
        self.assertEqual([(f["model_id"], f["config"]) for f in plan["fits"]], [("org/a", "Q3_K_M")])
        self.assertEqual(plan["fits"][0]["fp16_size_gb"], 0.994)
        reasons = {(r["model_id"], r["engine"]): r["reason"] for r in plan["rejected"]}
        self.assertEqual(reasons, {("org/b", "gguf"): "not_measured"})

    def test_both_engines_side_by_side(self):
        plan = plan_from_memory(self.MEM, 10.0, None, "org/a".split(), ["bitsandbytes", "gguf"])
        found = {(f["engine"], f["config"]) for f in plan["fits"]}
        self.assertEqual(found, {("bitsandbytes", "int8"), ("gguf", "Q3_K_M")})
        self.assertEqual(plan["recommended"]["config"], "int8")        # lowest quality loss
        self.assertEqual(plan["smallest"]["config"], "Q3_K_M")         # smallest file

    def test_size_limit_applies_per_engine(self):
        plan = plan_from_memory(self.MEM, 10.0, 0.5, ["org/a"], ["bitsandbytes", "gguf"])
        self.assertEqual([(f["engine"], f["config"]) for f in plan["fits"]], [("gguf", "Q3_K_M")])
        self.assertEqual([(r["engine"], r["reason"]) for r in plan["rejected"]], [("bitsandbytes", "too_big")])

    def test_unknown_engine_is_an_error(self):
        with self.assertRaises(ValueError):
            plan_from_memory(self.MEM, 10.0, None, engines=["tflite"])

    def test_duplicates_are_ignored(self):
        plan = plan_from_memory(self.MEM, 10.0, None, ["org/a"], ["gguf", "gguf"])
        self.assertEqual(len(plan["fits"]), 1)


if __name__ == "__main__":
    unittest.main()
