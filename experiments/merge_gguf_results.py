"""Fold GGUF benchmark results (results/gguf_*.json) into memory.json under each model's "gguf" key.

Only ladder types are kept (the ones the service tries). A model that already has GGUF data is left
alone unless --force is given, and the report says when the new numbers differ.

    python experiments/merge_gguf_results.py --results-dir results --memory memory.json
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gguf_engine import GGUF_LADDER  # noqa: E402


def entry_from_results(data):
    rows = {r["type"]: r for r in data.get("rows", [])}
    if "f16" not in rows:
        return None
    configs = {t: {"ppl_increase_pct": rows[t]["increase_pct"], "size_gb": round(rows[t]["size_mb"] / 1000, 3)}
               for t in GGUF_LADDER if t in rows}
    if not configs:
        return None
    return {"f16_ppl": rows["f16"]["ppl"], "f16_gb": round(rows["f16"]["size_mb"] / 1000, 3),
            "chunks": data.get("chunks", 24), "configs": configs}


def merge(memory, results, force=False):
    """Update `memory` in place. Returns a list of (model, outcome) lines."""
    report = []
    for data in results:
        model = data.get("model")
        new = entry_from_results(data)
        if not model or new is None:
            report.append((model or "?", "skipped: no fp16 baseline or no ladder types"))
            continue
        entry = memory.setdefault(model, {"configs": {}})
        old = entry.get("gguf")
        if old and not force:
            report.append((model, "kept existing" if old == new else "kept existing (new numbers differ; use --force)"))
            continue
        entry["gguf"] = new
        report.append((model, "updated" if old else "added"))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--memory", default="memory.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    results = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "gguf_*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "rows" in data:
            results.append(data)
    with open(args.memory, encoding="utf-8") as f:
        memory = json.load(f)
    for model, outcome in merge(memory, results, args.force):
        print(f"{model:<42} {outcome}")
    if not args.dry_run:
        with open(args.memory, "w", encoding="utf-8") as f:
            json.dump(memory, f, indent=2)
        print("saved", args.memory)


if __name__ == "__main__":
    main()
