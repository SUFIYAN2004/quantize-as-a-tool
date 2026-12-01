"""The laptop benchmark and the merge script, with a fake runner that behaves like the Windows tools."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import tests  # noqa: F401
from experiments.gguf_benchmark import (Bench, find_tool, parse_bench, summary_markdown)
from experiments.merge_gguf_results import entry_from_results, merge

SIZES = {"f16": 2_000_000, "Q3_K_M": 600_000, "Q4_K_M": 800_000, "Q5_K_M": 900_000, "Q8_0": 1_500_000}
PPLS = {"f16": 10.0, "Q3_K_M": 11.0, "Q4_K_M": 10.3, "Q5_K_M": 10.1, "Q8_0": 10.02}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sparse(path, size=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


def kind_of(path):
    return os.path.basename(path)[len("model-"):-len(".gguf")]


class FakeRunner:
    """Behaves like convert_hf_to_gguf.py, llama-quantize.exe, llama-perplexity.exe and llama-bench.exe."""

    def __init__(self, fail_quant=(), fail_ppl=(), fail_convert=False):
        self.calls, self.kwargs = [], []
        self.fail_quant, self.fail_ppl, self.fail_convert = set(fail_quant), set(fail_ppl), fail_convert

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        self.kwargs.append(kw)
        assert os.path.isdir(kw["cwd"]), "command started in a folder that does not exist"
        assert kw.get("encoding") == "utf-8", "output must be read as utf-8 (Windows defaults to cp1252)"
        done = subprocess.CompletedProcess
        exe = os.path.basename(cmd[0]).lower()
        if cmd[0] == sys.executable:
            if self.fail_convert:
                return done(cmd, 1, "", "ModuleNotFoundError: gguf")
            sparse(cmd[cmd.index("--outfile") + 1], SIZES["f16"])
            return done(cmd, 0, "", "")
        if exe.startswith("llama-quantize"):
            if cmd[3] in self.fail_quant:
                return done(cmd, 1, "", "unknown type")
            sparse(cmd[2], SIZES[cmd[3]])
            return done(cmd, 0, "", "")
        if exe.startswith("llama-perplexity"):
            kind = kind_of(cmd[cmd.index("-m") + 1])
            if kind in self.fail_ppl:
                return done(cmd, 0, "", "error: could not load model")
            return done(cmd, 0, "", f"Final estimate: PPL = {PPLS[kind]} +/- 0.1")
        if exe.startswith("llama-bench"):
            gpu = int(cmd[cmd.index("-ngl") + 1]) > 0
            rows = [{"n_prompt": 512, "n_gen": 0, "n_gpu_layers": 99 if gpu else 0, "avg_ts": 900.5 if gpu else 90.5},
                    {"n_prompt": 0, "n_gen": 128, "n_gpu_layers": 99 if gpu else 0, "avg_ts": 40.25 if gpu else 12.75}]
            return done(cmd, 0, json.dumps(rows), "log line")
        raise AssertionError(f"unexpected command {cmd}")


class Setup(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.bin = os.path.join(self.root, "llama win x64")            # a folder name with spaces, as on Windows
        for tool in ("llama-quantize.exe", "llama-perplexity.exe", "llama-bench.exe"):
            sparse(os.path.join(self.bin, tool))
        self.convert = os.path.join(self.root, "src", "convert_hf_to_gguf.py")
        sparse(self.convert)
        self.out = os.path.join(self.root, "results")
        self.downloads = []

    def downloader(self, model_id, local_dir):
        self.downloads.append(model_id)
        os.makedirs(local_dir, exist_ok=True)

    def bench(self, runner=None, **kw):
        self.runner = runner or FakeRunner()
        return Bench(self.bin, self.convert, os.path.join(self.root, "work"), os.path.join(self.root, "wiki.txt"),
                     runner=self.runner, downloader=self.downloader, hardware="test laptop",
                     log=lambda *_: None, **kw)


class Tools(Setup):
    def test_find_tool_handles_exe_and_missing(self):
        self.assertTrue(find_tool(self.bin, "llama-quantize").endswith("llama-quantize.exe"))
        sparse(os.path.join(self.bin, "plain-tool"))
        self.assertTrue(find_tool(self.bin, "plain-tool").endswith("plain-tool"))
        with self.assertRaises(FileNotFoundError) as ctx:
            find_tool(self.bin, "llama-nothing")
        self.assertIn("llama-quantize.exe", str(ctx.exception))
        with self.assertRaises(FileNotFoundError):
            find_tool(os.path.join(self.root, "nope"), "llama-quantize")

    def test_parse_bench_json(self):
        rows = [{"n_prompt": 512, "n_gen": 0, "avg_ts": 123.456}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 9.876}]
        self.assertEqual(parse_bench("noise\n" + json.dumps(rows) + "\nmore"), {"pp_ts": 123.46, "tg_ts": 9.88})

    def test_parse_bench_table_fallback(self):
        table = ("| model | size | params | backend | ngl | test | t/s |\n|---|---|---|---|---|---|---|\n"
                 "| qwen2 1.5B | 1.0 GiB | 1.54 B | Vulkan | 99 | pp512 | 1234.50 ± 12.3 |\n"
                 "| qwen2 1.5B | 1.0 GiB | 1.54 B | Vulkan | 99 | tg128 | 55.25 ± 1.0 |\n")
        self.assertEqual(parse_bench(table), {"pp_ts": 1234.5, "tg_ts": 55.25})

    def test_parse_bench_partial_and_garbage(self):
        self.assertEqual(parse_bench(json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 5}])),
                         {"pp_ts": 5, "tg_ts": None})
        self.assertIsNone(parse_bench("error: failed to load"))
        self.assertIsNone(parse_bench(None))


class RunModel(Setup):
    def test_full_run(self):
        data = self.bench().run_model("org/Model-1B", self.out)
        self.assertEqual([r["type"] for r in data["rows"]], ["f16", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0"])
        by = {r["type"]: r for r in data["rows"]}
        self.assertEqual(by["Q4_K_M"]["increase_pct"], 3.0)
        self.assertEqual(by["Q3_K_M"]["increase_pct"], 10.0)
        self.assertEqual(by["f16"]["size_mb"], 2)
        self.assertEqual(data["hardware"], "test laptop")
        self.assertEqual(data["errors"], [])
        self.assertEqual(len(data["speed"]), 10)                      # 5 files x (CPU, GPU)
        cpu = [s for s in data["speed"] if s["ngl"] == 0][0]
        self.assertEqual((cpu["pp_ts"], cpu["tg_ts"]), (90.5, 12.75))
        saved = os.path.join(self.out, "gguf_org_Model-1B.json")
        with open(saved) as f:
            self.assertEqual(json.load(f)["rows"], data["rows"])

    def test_perplexity_is_cpu_only_and_commands_are_well_formed(self):
        self.bench().run_model("org/Model-1B", self.out)
        ppl_cmds = [c for c in self.runner.calls if os.path.basename(c[0]).startswith("llama-perplexity")]
        self.assertEqual(len(ppl_cmds), 5)
        for cmd in ppl_cmds:
            self.assertEqual(cmd[cmd.index("-ngl") + 1], "0")
            self.assertEqual(cmd[cmd.index("--chunks") + 1], "24")
            self.assertEqual(cmd[cmd.index("-c") + 1], "512")
        self.assertTrue(all(isinstance(part, str) for c in self.runner.calls for part in c))
        bench_cmds = [c for c in self.runner.calls if os.path.basename(c[0]).startswith("llama-bench")]
        self.assertTrue(all(c[c.index("-o") + 1] == "json" for c in bench_cmds))
        self.assertEqual(self.downloads, ["org/Model-1B"])

    def test_a_finished_run_does_nothing_the_second_time(self):
        bench = self.bench()
        first = bench.run_model("org/Model-1B", self.out)
        calls = len(self.runner.calls)
        second = bench.run_model("org/Model-1B", self.out)
        self.assertEqual(len(self.runner.calls), calls)
        self.assertEqual(second["rows"], first["rows"])
        self.assertEqual(len(second["speed"]), 10)

    def test_an_interrupted_run_resumes_where_it_stopped(self):
        bench = self.bench()
        bench.run_model("org/Model-1B", self.out)
        path = os.path.join(self.out, "gguf_org_Model-1B.json")
        with open(path) as f:
            data = json.load(f)
        data["rows"] = [r for r in data["rows"] if r["type"] != "Q5_K_M"]
        data["speed"] = [s for s in data["speed"] if s["type"] != "Q5_K_M"]
        with open(path, "w") as f:
            json.dump(data, f)
        before = len(self.runner.calls)
        bench.run_model("org/Model-1B", self.out)
        new = self.runner.calls[before:]
        names = sorted(os.path.basename(c[0]).split(".")[0] for c in new)
        self.assertEqual(names, ["llama-bench", "llama-bench", "llama-perplexity"])

    def test_a_failed_type_is_recorded_and_the_rest_continue(self):
        data = self.bench(FakeRunner(fail_quant={"Q3_K_M"}, fail_ppl={"Q5_K_M"})).run_model("org/m", self.out)
        self.assertEqual([r["type"] for r in data["rows"]], ["f16", "Q4_K_M", "Q8_0"])
        self.assertEqual(len(data["errors"]), 2)
        self.assertTrue(any("Q3_K_M" in e for e in data["errors"]))
        self.assertTrue(any("Q5_K_M" in e for e in data["errors"]))
        self.assertNotIn("Q3_K_M", {s["type"] for s in data["speed"]})

    def test_baseline_failure_stops_the_model(self):
        with self.assertRaises(RuntimeError):
            self.bench(FakeRunner(fail_ppl={"f16"})).run_model("org/m", self.out)

    def test_conversion_failure_names_the_problem(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.bench(FakeRunner(fail_convert=True)).run_model("org/m", self.out)
        self.assertIn("conversion failed", str(ctx.exception))
        self.assertIn("gguf", str(ctx.exception))
        self.assertFalse(os.path.exists(os.path.join(self.root, "work", "org_m", "model-f16.gguf")))

    def test_speed_can_be_skipped(self):
        data = self.bench(speed=False).run_model("org/m", self.out)
        self.assertEqual(data["speed"], [])
        self.assertFalse(any(os.path.basename(c[0]).startswith("llama-bench") for c in self.runner.calls))

    def test_thread_count_is_passed_on(self):
        self.bench(threads=6).run_model("org/m", self.out)
        perplexity = [c for c in self.runner.calls if os.path.basename(c[0]).startswith("llama-perplexity")][0]
        self.assertEqual(perplexity[perplexity.index("-t") + 1], "6")

    def test_summary_table(self):
        data = self.bench().run_model("org/m", self.out, types=["Q4_K_M", "Q8_0"])
        table = summary_markdown([data])
        self.assertIn("org/m", table)
        self.assertIn("n/a", table)                                 # Q3_K_M and Q5_K_M were not requested
        self.assertIn("+3.0%", table)
        self.assertIn("Generation tokens/s", table)


class Merge(unittest.TestCase):
    def results(self):
        return {"model": "org/new", "chunks": 24, "ctx": 512, "rows": [
            {"type": "f16", "size_mb": 3000, "ppl": 9.0, "increase_pct": 0.0},
            {"type": "Q3_K_M", "size_mb": 900, "ppl": 9.9, "increase_pct": 10.0},
            {"type": "Q4_0", "size_mb": 850, "ppl": 11.0, "increase_pct": 22.22},
            {"type": "Q4_K_M", "size_mb": 1000, "ppl": 9.3, "increase_pct": 3.33}]}

    def test_only_ladder_types_are_kept(self):
        entry = entry_from_results(self.results())
        self.assertEqual(entry["f16_gb"], 3.0)
        self.assertEqual(entry["chunks"], 24)
        self.assertEqual(entry["configs"], {"Q3_K_M": {"ppl_increase_pct": 10.0, "size_gb": 0.9},
                                            "Q4_K_M": {"ppl_increase_pct": 3.33, "size_gb": 1.0}})

    def test_results_without_a_baseline_are_skipped(self):
        bad = self.results()
        bad["rows"] = bad["rows"][1:]
        self.assertIsNone(entry_from_results(bad))
        memory = {}
        self.assertIn("skipped", merge(memory, [bad])[0][1])
        self.assertEqual(memory, {})

    def test_new_model_is_added_without_touching_other_keys(self):
        memory = {"org/old": {"fp16_ppl": 17.0, "configs": {"int8": {"ppl_increase_pct": 1.0, "size_gb": 0.6}}}}
        report = merge(memory, [self.results()])
        self.assertEqual(report, [("org/new", "added")])
        self.assertEqual(memory["org/new"]["configs"], {})
        self.assertIn("gguf", memory["org/new"])
        self.assertNotIn("gguf", memory["org/old"])
        self.assertEqual(memory["org/old"]["fp16_ppl"], 17.0)

    def test_existing_gguf_data_is_kept_unless_forced(self):
        memory = {}
        merge(memory, [self.results()])
        self.assertEqual(merge(memory, [self.results()])[0][1], "kept existing")
        changed = self.results()
        changed["rows"][1]["increase_pct"] = 12.0
        self.assertIn("differ", merge(memory, [changed])[0][1])
        self.assertEqual(memory["org/new"]["gguf"]["configs"]["Q3_K_M"]["ppl_increase_pct"], 10.0)
        self.assertEqual(merge(memory, [changed], force=True)[0][1], "updated")
        self.assertEqual(memory["org/new"]["gguf"]["configs"]["Q3_K_M"]["ppl_increase_pct"], 12.0)

    def test_the_colab_results_reproduce_what_memory_json_already_holds(self):
        with open(os.path.join(ROOT, "results", "gguf_qwen2.5-0.5b.json")) as f:
            colab = json.load(f)
        with open(os.path.join(ROOT, "memory.json")) as f:
            memory = json.load(f)
        self.assertEqual(merge(memory, [colab]), [("Qwen/Qwen2.5-0.5B", "kept existing")])

    def test_command_line(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with open(os.path.join(tmp, "gguf_org_new.json"), "w") as f:
            json.dump(self.results(), f)
        memory = os.path.join(tmp, "memory.json")
        with open(memory, "w") as f:
            json.dump({}, f)
        script = os.path.join(ROOT, "experiments", "merge_gguf_results.py")
        subprocess.run([sys.executable, script, "--results-dir", tmp, "--memory", memory, "--dry-run"],
                       capture_output=True, text=True, check=True)
        with open(memory) as f:
            self.assertEqual(json.load(f), {})
        r = subprocess.run([sys.executable, script, "--results-dir", tmp, "--memory", memory],
                           capture_output=True, text=True, check=True)
        self.assertIn("added", r.stdout)
        with open(memory) as f:
            self.assertIn("org/new", json.load(f))


if __name__ == "__main__":
    unittest.main()
