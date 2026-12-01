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


if __name__ == "__main__":
    unittest.main()
