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


if __name__ == "__main__":
    unittest.main()
