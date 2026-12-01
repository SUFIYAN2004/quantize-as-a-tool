"""Answers "which known models fit my limits?" from the measurement cache.

Pure Python, no GPU: an agent can call this cheaply before it asks for an
expensive quantization job. It mirrors each engine's rule, so the config it
recommends for a model is the one a job with the same budget will deliver.
"""
from gguf_engine import GGUF_LADDER

# Same order each engine tries them (smallest first).
LADDER = ["nf4+double_quant", "nf4", "int8"]
LADDERS = {"bitsandbytes": LADDER, "gguf": GGUF_LADDER}

SIZE_BASIS = ("bitsandbytes: weights memory footprint in GB; gguf: file size in GB; "
              "both exclude activations and the KV cache")


def _configs(entry, engine):
    entry = entry or {}
    if engine == "gguf":
        return (entry.get("gguf") or {}).get("configs") or {}
    return entry.get("configs") or {}


def _fp16_gb(entry, engine):
    entry = entry or {}
    return (entry.get("gguf") or {}).get("f16_gb") if engine == "gguf" else entry.get("fp16_gb")


def plan_from_memory(mem, budget_pct, max_size_gb=None, model_ids=None, engines=("bitsandbytes",)):
    ids = list(model_ids) if model_ids else sorted(mem)
    engines = [e for e in dict.fromkeys(engines)]
    unknown = [e for e in engines if e not in LADDERS]
    if unknown:
        raise ValueError(f"unknown engine(s): {unknown}")
    fits, rejected = [], []

    for mid in ids:
        for engine in engines:
            ladder = LADDERS[engine]
            entry = mem.get(mid)
            cfgs = _configs(entry, engine)
            if not cfgs:
                rejected.append({"model_id": mid, "engine": engine, "reason": "not_measured",
                                 "detail": f"no {engine} measurements yet; submit a quantize job to measure it"})
                continue

            unmeasured = [n for n in ladder if n not in cfgs]
            winner = next((n for n in ladder
                           if n in cfgs and cfgs[n]["ppl_increase_pct"] <= budget_pct), None)

            if winner is None:
                best = min(c["ppl_increase_pct"] for c in cfgs.values())
                detail = f"best measured perplexity increase is {best}%, above the {budget_pct}% budget"
                if unmeasured:
                    detail += f"; not yet measured: {', '.join(unmeasured)}"
                rejected.append({"model_id": mid, "engine": engine, "reason": "over_budget", "detail": detail})
                continue

            stats = cfgs[winner]
            item = {"model_id": mid, "engine": engine, "config": winner,
                    "ppl_increase_pct": stats["ppl_increase_pct"],
                    "size_gb": stats["size_gb"],
                    "fp16_size_gb": _fp16_gb(entry, engine)}

            if max_size_gb is not None and stats["size_gb"] > max_size_gb:
                rejected.append({"model_id": mid, "engine": engine, "reason": "too_big",
                                 "detail": f"{winner} needs {stats['size_gb']} GB, limit is {max_size_gb} GB"})
                continue
            fits.append(item)

    fits.sort(key=lambda f: (f["ppl_increase_pct"], f["size_gb"]))
    return {
        "status": "PLAN",
        "source": "measurement_cache",
        "budget_pct": budget_pct,
        "max_size_gb": max_size_gb,
        "engines": engines,
        "size_basis": SIZE_BASIS,
        "recommended": fits[0] if fits else None,       # lowest quality loss
        "smallest": min(fits, key=lambda f: (f["size_gb"], f["ppl_increase_pct"])) if fits else None,
        "fits": fits,
        "rejected": rejected,
    }
