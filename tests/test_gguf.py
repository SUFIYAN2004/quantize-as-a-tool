"""The GGUF experiment: the helper functions, and that the README's claims match the stored results."""
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.gguf_benchmark import increase_pct, parse_ppl  # noqa: E402

with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as _f:
    README = _f.read()
with open(os.path.join(ROOT, "results", "gguf_qwen2.5-0.5b.json")) as _f:
    GGUF = json.load(_f)
with open(os.path.join(ROOT, "memory.json")) as _f:
    MEMORY = json.load(_f)


class ParsePerplexity(unittest.TestCase):
    def test_reads_the_final_estimate(self):
        out = "[1]13.1,[2]13.4,\nFinal estimate: PPL = 13.2557 +/- 0.40526\nllama_perf_context_print: ..."
        self.assertEqual(parse_ppl(out), 13.2557)

    def test_missing_or_empty_output(self):
        self.assertIsNone(parse_ppl(""))
        self.assertIsNone(parse_ppl(None))
        self.assertIsNone(parse_ppl("error: failed to load model"))

    def test_increase_pct(self):
        self.assertEqual(increase_pct(110.0, 100.0), 10.0)
        self.assertEqual(increase_pct(100.0, 100.0), 0.0)


class StoredResults(unittest.TestCase):
    def test_schema_and_baseline(self):
        rows = GGUF["rows"]
        self.assertEqual(rows[0]["type"], "f16")
        self.assertEqual(rows[0]["increase_pct"], 0.0)
        self.assertGreaterEqual(len(rows), 4)
        for r in rows:
            self.assertGreater(r["size_mb"], 0)
            self.assertGreater(r["ppl"], 0)

    def test_stored_percentages_follow_from_the_perplexities(self):
        base = GGUF["rows"][0]["ppl"]
        for r in GGUF["rows"][1:]:
            self.assertAlmostEqual(r["increase_pct"], increase_pct(r["ppl"], base), places=2, msg=r["type"])

    def test_quantized_files_are_smaller_than_fp16(self):
        full = GGUF["rows"][0]["size_mb"]
        for r in GGUF["rows"][1:]:
            self.assertLess(r["size_mb"], full, r["type"])


class ReadmeMatchesGguf(unittest.TestCase):
    ROW = re.compile(r"^\|\s*(f16|Q\w+)\s*\|\s*(\d+) MB\s*\|\s*([\d.]+)\s*\|\s*(baseline|\+[\d.]+%)\s*\|$", re.M)

    def test_table_matches_the_results_file(self):
        found = {m.group(1): m.groups() for m in self.ROW.finditer(README)}
        self.assertEqual(set(found), {r["type"] for r in GGUF["rows"]}, "GGUF table not found in README")
        for r in GGUF["rows"]:
            _, size, ppl, change = found[r["type"]]
            self.assertEqual(int(size), r["size_mb"], r["type"])
            self.assertAlmostEqual(float(ppl), r["ppl"], places=4, msg=r["type"])
            expected = "baseline" if r["type"] == "f16" else f"+{r['increase_pct']}%"
            self.assertEqual(change, expected, r["type"])

    def test_headline_claims_hold_against_our_own_results(self):
        # README: Q4_K_M is smaller than our NF4 and loses much less quality; Q8_0 beats int8.
        gguf = {r["type"]: r for r in GGUF["rows"]}
        ours = MEMORY["Qwen/Qwen2.5-0.5B"]["configs"]
        self.assertLess(gguf["Q4_K_M"]["size_mb"], ours["nf4"]["size_gb"] * 1000)
        self.assertLess(gguf["Q4_K_M"]["increase_pct"] * 2, ours["nf4"]["ppl_increase_pct"])
        self.assertLess(gguf["Q8_0"]["size_mb"], ours["int8"]["size_gb"] * 1000)
        self.assertLess(gguf["Q8_0"]["increase_pct"], ours["int8"]["ppl_increase_pct"])
        # NF4 fails a 10% budget; the plain 4-bit GGUF type does too (the sanity check in the README).
        self.assertGreater(ours["nf4"]["ppl_increase_pct"], 10)
        self.assertGreater(gguf["Q4_0"]["increase_pct"], 10)
        self.assertLess(gguf["Q3_K_M"]["increase_pct"], gguf["Q4_0"]["increase_pct"])


class MemoryHoldsTheMeasuredGgufResults(unittest.TestCase):
    def test_memory_matches_the_results_file(self):
        stored = MEMORY["Qwen/Qwen2.5-0.5B"]["gguf"]
        rows = {r["type"]: r for r in GGUF["rows"]}
        self.assertEqual(stored["f16_ppl"], rows["f16"]["ppl"])
        self.assertEqual(stored["chunks"], GGUF["chunks"])
        self.assertAlmostEqual(stored["f16_gb"], rows["f16"]["size_mb"] / 1000, places=3)
        self.assertEqual(set(stored["configs"]), {"Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0"})
        for qtype, cfg in stored["configs"].items():
            self.assertEqual(cfg["ppl_increase_pct"], rows[qtype]["increase_pct"], qtype)
            self.assertAlmostEqual(cfg["size_gb"], rows[qtype]["size_mb"] / 1000, places=3, msg=qtype)

    def test_the_two_engines_do_not_share_keys(self):
        entry = MEMORY["Qwen/Qwen2.5-0.5B"]
        self.assertIn("configs", entry)
        self.assertNotIn("Q4_K_M", entry["configs"])
        self.assertNotIn("int8", entry["gguf"]["configs"])

    def test_readme_claim_at_a_10_percent_budget(self):
        # README: on Qwen2.5-0.5B at 10%, GGUF reaches 0.355 GB where bitsandbytes needs int8 at 0.63 GB.
        from budget_planner import plan_from_memory
        plan = plan_from_memory(MEMORY, 10.0, None, ["Qwen/Qwen2.5-0.5B"], ["bitsandbytes", "gguf"])
        by_engine = {f["engine"]: f for f in plan["fits"]}
        self.assertEqual((by_engine["gguf"]["config"], by_engine["gguf"]["size_gb"]), ("Q3_K_M", 0.355))
        self.assertEqual((by_engine["bitsandbytes"]["config"], by_engine["bitsandbytes"]["size_gb"]), ("int8", 0.63))
        self.assertEqual(plan["smallest"]["engine"], "gguf")
        # and the 8% case: Q3_K_M (+8.11%) no longer passes, Q4_K_M does
        plan8 = plan_from_memory(MEMORY, 8.0, None, ["Qwen/Qwen2.5-0.5B"], ["gguf"])
        self.assertEqual(plan8["fits"][0]["config"], "Q4_K_M")


# --------------------------------------------------------------------------
# The laptop run: README tables against the stored data
# --------------------------------------------------------------------------
LAPTOP_MODELS = ["TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B",
                 "Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-0.5B"]
HINT = "upload memory.json and the results folder from the laptop run"


def laptop_results(model):
    name = "gguf_" + re.sub(r"[^A-Za-z0-9._-]", "_", model) + ".json"
    path = os.path.join(ROOT, "results", name)
    assert os.path.exists(path), f"{name} is missing: {HINT}"
    with open(path) as f:
        return json.load(f)


def readme_rows(heading):
    """Table rows (as lists of cells) under a README heading."""
    block = README.split(heading, 1)[1].split("\n\n")
    rows = []
    for chunk in block[1:4]:
        if chunk.lstrip().startswith("|"):
            for line in chunk.splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if cells and "/" in cells[0]:
                    rows.append(cells)
            break
    return rows


class LaptopRun(unittest.TestCase):
    def test_result_files(self):
        for model in LAPTOP_MODELS:
            data = laptop_results(model)
            self.assertEqual(data["model"], model)
            self.assertEqual({r["type"] for r in data["rows"]}, {"f16", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0"}, model)
            self.assertEqual(data["chunks"], 24)
            self.assertEqual(data["errors"], [], model)
            self.assertEqual(len(data["speed"]), 10, model)
            self.assertIn("Vulkan", data["hardware"])

    def test_every_model_with_gguf_data_is_in_memory(self):
        measured = {m for m, e in MEMORY.items() if e.get("gguf")}
        self.assertEqual(measured, set(LAPTOP_MODELS), HINT)

    def test_quantized_files_are_smaller_than_fp16(self):
        for model in LAPTOP_MODELS:
            cfg = MEMORY[model]["gguf"]
            for t, c in cfg["configs"].items():
                self.assertLess(c["size_gb"], cfg["f16_gb"], f"{model} {t}")
            sizes = [cfg["configs"][t]["size_gb"] for t in ("Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0")]
            self.assertEqual(sizes, sorted(sizes), model)


class ReadmeLaptopTables(unittest.TestCase):
    def test_size_and_quality_table(self):
        rows = readme_rows("**File size and perplexity change**")
        self.assertEqual({r[0] for r in rows}, set(LAPTOP_MODELS))
        for cells in rows:
            cfg = MEMORY[cells[0]]["gguf"]
            expected = [f"{round(cfg['f16_gb'] * 1000)} MB"] + [
                f"{round(cfg['configs'][t]['size_gb'] * 1000)} MB, {cfg['configs'][t]['ppl_increase_pct']:+.2f}%"
                for t in ("Q3_K_M", "Q4_K_M", "Q5_K_M", "Q8_0")]
            self.assertEqual(cells[1:], expected, cells[0])

    def test_ten_percent_table_matches_the_planner(self):
        from budget_planner import plan_from_memory
        plan = plan_from_memory(MEMORY, 10.0, None, None, ["bitsandbytes", "gguf"])
        picked = {(f["model_id"], f["engine"]): f for f in plan["fits"]}
        label = {"nf4+double_quant": "NF4", "nf4": "NF4 (no double quant)", "int8": "int8"}

        def cell(model, engine):
            f = picked.get((model, engine))
            if not f:
                return "n/a"
            name = label.get(f["config"], f["config"])
            return f"{name} {f['size_gb']} GB (+{f['ppl_increase_pct']:.2f}%)"
        rows = readme_rows("**What each engine picks at a 10% quality budget**")
        self.assertEqual({r[0] for r in rows}, set(MEMORY), "every measured model should be in the table")
        for model, bnb, gguf in rows:
            self.assertEqual(bnb, cell(model, "bitsandbytes"), model)
            self.assertEqual(gguf, cell(model, "gguf"), model)

    def test_speed_table_matches_the_result_files(self):
        rows = readme_rows("**Generation speed on that laptop**")
        self.assertEqual({r[0] for r in rows}, set(LAPTOP_MODELS))
        for model, f16_cpu, q4_cpu, f16_gpu, q4_gpu in rows:
            speed = {(s["type"], s["ngl"]): s["tg_ts"] for s in laptop_results(model)["speed"]}
            for shown, key in ((f16_cpu, ("f16", 0)), (q4_cpu, ("Q4_K_M", 0)),
                               (f16_gpu, ("f16", 99)), (q4_gpu, ("Q4_K_M", 99))):
                self.assertAlmostEqual(float(shown), speed[key], delta=0.01, msg=f"{model} {key}")

    def test_the_speedup_claim_in_the_readme(self):
        # README: quantized files generated roughly 1.7 to 2.7 times faster than fp16.
        ratios = []
        for model in LAPTOP_MODELS:
            speed = {(s["type"], s["ngl"]): s["tg_ts"] for s in laptop_results(model)["speed"]}
            ratios += [speed[("Q4_K_M", ngl)] / speed[("f16", ngl)] for ngl in (0, 99)]
        self.assertGreaterEqual(min(ratios), 1.6)
        self.assertLessEqual(max(ratios), 2.8)


if __name__ == "__main__":
    unittest.main()
