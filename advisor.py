"""Advice logic for the frontend (app.py): a machine, a quality budget and a model choice in,
measured options out. Pure Python and fully tested; every number comes from memory.json.

Quality loss is the perplexity increase against the same model at full precision. It is not a
task benchmark, and it cannot say that one model is better than another.
"""
import time

import requests

from agent_client import download_artifact
from budget_planner import plan_from_memory
from verify_report import verify_report

PRESETS = {"Careful (5%)": 5.0, "Balanced (10%)": 10.0, "Aggressive (15%)": 15.0}
GPU_KINDS = ["No GPU", "NVIDIA", "AMD or Intel (Vulkan)"]
ENGINE_CHOICES = ["Let the tool decide", "GGUF (llama.cpp)", "bitsandbytes (NVIDIA only)"]
TASKS = ["General", "Coding", "Writing", "Chat"]
FORMAT_NAMES = {"nf4+double_quant": "NF4", "nf4": "NF4 (no double quant)"}
ENGINE_NAMES = {"gguf": "GGUF", "bitsandbytes": "bitsandbytes"}


class ServiceError(RuntimeError):
    pass


def format_name(engine, config):
    return f"{ENGINE_NAMES[engine]} {FORMAT_NAMES.get(config, config)}"


# ---------------------------------------------------------------- the machine
def weights_memory_gb(ram_gb, gpu_kind, vram_gb, override_gb=0.0):
    """How much memory to allow for the weights, and why. These are assumptions, not measurements."""
    if override_gb and override_gb > 0:
        return round(float(override_gb), 2), f"set by you ({override_gb:g} GB)"
    cpu = round(0.35 * ram_gb, 2)
    if gpu_kind != "No GPU" and vram_gb and vram_gb > 0:
        gpu = round(0.7 * vram_gb, 2)
        return gpu, (f"about 70% of your {vram_gb:g} GB graphics memory, so the model runs fully on the GPU "
                     f"with room for the context. On the CPU alone, about 35% of your {ram_gb:g} GB of RAM "
                     f"({cpu} GB) would work, more slowly")
    return cpu, f"about 35% of your {ram_gb:g} GB of RAM, leaving room for the system and the context"


def allowed_engines(gpu_kind, preference):
    """(engines, notes). bitsandbytes needs an NVIDIA GPU; GGUF runs anywhere."""
    notes = []
    if gpu_kind != "NVIDIA":
        notes.append("bitsandbytes needs an NVIDIA graphics card, so it is left out for this machine.")
    if preference.startswith("GGUF"):
        return ["gguf"], notes
    if preference.startswith("bitsandbytes"):
        if gpu_kind == "NVIDIA":
            return ["bitsandbytes"], notes
        notes.append("You asked for bitsandbytes, which needs NVIDIA. Showing GGUF instead.")
        return ["gguf"], notes
    return (["gguf", "bitsandbytes"] if gpu_kind == "NVIDIA" else ["gguf"]), notes


# ---------------------------------------------------------------- tables
def _tags(fits):
    if not fits:
        return {}
    best = min(fits, key=lambda f: (f["ppl_increase_pct"], f["size_gb"]))
    small = min(fits, key=lambda f: (f["size_gb"], f["ppl_increase_pct"]))
    tags = {}
    tags.setdefault(id(best), []).append("lowest quality loss")
    tags.setdefault(id(small), []).append("smallest")
    return tags


def option_rows(fits):
    tags = _tags(fits)
    return [{"Model": f["model_id"], "Format": format_name(f["engine"], f["config"]),
             "Size (GB)": f["size_gb"], "Quality loss": f"{f['ppl_increase_pct']:+.2f}%",
             "Note": ", ".join(tags.get(id(f), []))} for f in fits]


def _configs(memory, model, engine):
    entry = memory.get(model) or {}
    return ((entry.get("gguf") or {}).get("configs") or {}) if engine == "gguf" else (entry.get("configs") or {})


def all_formats(memory, model, budget_pct, limit_gb, engines):
    """Every measured format of one model, with why it does or does not fit."""
    rows = []
    for engine in engines:
        for config, c in _configs(memory, model, engine).items():
            problems = []
            if c["ppl_increase_pct"] > budget_pct:
                problems.append("over your quality budget")
            if c["size_gb"] > limit_gb:
                problems.append("too big for your memory")
            rows.append({"Format": format_name(engine, config), "Size (GB)": c["size_gb"],
                         "Quality loss": f"{c['ppl_increase_pct']:+.2f}%",
                         "Fits": "yes" if not problems else "no: " + " and ".join(problems)})
    return sorted(rows, key=lambda r: r["Size (GB)"])


# ---------------------------------------------------------------- the verdict
def assess_model(memory, model, budget_pct, limit_gb, engines, plan):
    mine = [f for f in plan["fits"] if f["model_id"] == model]
    if mine:
        best = min(mine, key=lambda f: (f["ppl_increase_pct"], f["size_gb"]))
        small = min(mine, key=lambda f: (f["size_gb"], f["ppl_increase_pct"]))
        detail = (f"Lowest quality loss: {format_name(best['engine'], best['config'])}, {best['size_gb']} GB, "
                  f"{best['ppl_increase_pct']:+.2f}%. Smallest: {format_name(small['engine'], small['config'])}, "
                  f"{small['size_gb']} GB, {small['ppl_increase_pct']:+.2f}%.")
        return {"level": "ok", "title": f"{model} fits your machine and your quality budget", "detail": detail}

    entry = memory.get(model) or {}
    measured_with = [e for e in ("bitsandbytes", "gguf") if _configs(memory, model, e)]
    if not measured_with:
        return {"level": "info", "title": f"We have no measurements for {model}",
                "detail": "The service can measure it (up to 3B parameters with bitsandbytes, 2B with GGUF), "
                          "which takes minutes. Meanwhile, these measured models fit your machine."}
    usable = [e for e in measured_with if e in engines]
    if not usable:
        names = " and ".join(ENGINE_NAMES[e] for e in measured_with)
        return {"level": "info", "title": f"{model} was only measured with {names}",
                "detail": "That format family is not available for your machine or your choice. "
                          "The service can measure it with another format, which takes minutes."}
    rej = [r for r in plan["rejected"] if r["model_id"] == model and r["engine"] in usable]
    too_big = [r for r in rej if r["reason"] == "too_big"]
    if too_big:
        return {"level": "error", "title": f"{model} is too big for {limit_gb} GB of memory",
                "detail": " ".join(r["detail"] + "." for r in too_big)}
    best = min(c["ppl_increase_pct"] for e in usable for c in _configs(memory, model, e).values())
    return {"level": "warn", "title": f"{model} would lose more quality than your {budget_pct:g}% budget",
            "detail": f"The best measured loss for it is {best:+.2f}%. Raise the budget to at least that, "
                      f"or pick one of the models below."}


def task_note(task, memory, fits):
    if task == "Coding":
        coders = sorted(m for m in memory if "coder" in m.lower())
        if not coders:
            return "No code-specialised model has been measured."
        fitting = [m for m in coders if any(f["model_id"] == m for f in fits)]
        which = ", ".join(fitting or coders)
        return (f"{which} is code-specialised (by its name). There is no coding benchmark here, "
                f"so this is a preference, not a measured result." + ("" if fitting else " It does not fit your limits."))
    if task in ("Writing", "Chat"):
        return f"There is no {task.lower()} benchmark here, so the choice below is by size and measured quality loss only."
    return ""


def advise(memory, model, ram_gb, gpu_kind, vram_gb, budget_pct, task="General",
           engine_pref=ENGINE_CHOICES[0], override_gb=0.0):
    limit, limit_note = weights_memory_gb(ram_gb, gpu_kind, vram_gb, override_gb)
    engines, engine_notes = allowed_engines(gpu_kind, engine_pref)
    plan = plan_from_memory(memory, budget_pct, limit, None, engines)
    mine = [f for f in plan["fits"] if f["model_id"] == model]
    others = [f for f in plan["fits"] if f["model_id"] != model]
    return {
        "model": model, "budget_pct": budget_pct, "limit_gb": limit, "limit_note": limit_note,
        "engines": engines, "engine_notes": engine_notes,
        "verdict": assess_model(memory, model, budget_pct, limit, engines, plan),
        "fits": mine + others, "same_model": option_rows(mine), "others": option_rows(others[:8]),
        "formats": all_formats(memory, model, budget_pct, limit, engines),
        "left_out": [{"Model": r["model_id"], "Format family": ENGINE_NAMES[r["engine"]],
                      "Why": r["reason"].replace("_", " "), "Detail": r["detail"]}
                     for r in plan["rejected"] if r["reason"] != "not_measured"],
        "task_note": task_note(task, memory, plan["fits"]),
    }


# ---------------------------------------------------------------- the service
def fetch_public_key(base_url, requests_mod=requests):
    try:
        r = requests_mod.get(base_url.rstrip("/") + "/public-key", timeout=30)
        return r.json()["public_key"]
    except Exception as e:   # noqa: BLE001
        raise ServiceError("could not get the service's public key: " + type(e).__name__)


def submit_and_wait(base_url, api_key, model_id, budget_pct, engine, requests_mod=requests, poll=10,
                    timeout=3600, on_status=None, sleep=time.sleep):
    base, headers = base_url.rstrip("/"), {"X-API-Key": api_key}
    try:
        r = requests_mod.post(base + "/jobs", headers=headers, timeout=60,
                              json={"model_id": model_id, "accuracy_budget_pct": budget_pct, "engine": engine})
    except requests_mod.RequestException as e:
        raise ServiceError("service unreachable: " + type(e).__name__)
    if r.status_code == 401:
        raise ServiceError("wrong API key")
    if r.status_code != 200:
        raise ServiceError(f"the service answered HTTP {r.status_code}")
    job_id, last, deadline = r.json()["job_id"], None, time.time() + timeout
    while time.time() < deadline:
        try:
            j = requests_mod.get(f"{base}/jobs/{job_id}", headers=headers, timeout=60).json()
        except requests_mod.RequestException as e:
            raise ServiceError("service unreachable: " + type(e).__name__)
        if j.get("status") != last and on_status:
            on_status(j.get("status"))
        last = j.get("status")
        if last == "DONE":
            return j["result"]
        if last == "FAILED":
            raise ServiceError("the job failed: " + str(j.get("error")))
        sleep(poll)
    raise ServiceError("timed out waiting for the job")


def compress_and_fetch(base_url, api_key, option, budget_pct, dest_dir, requests_mod=requests, **kw):
    """Run the job, check the signed receipt, download the artifact and check its hash."""
    result = submit_and_wait(base_url, api_key, option["model_id"], budget_pct, option["engine"],
                             requests_mod=requests_mod, **kw)
    out = {"result": result, "signature_ok": None, "download": None,
           "key_note": "the key was fetched from the service itself, so this detects tampering in transit "
                       "but does not prove who runs the service"}
    if not result.get("signature"):
        return out                                           # REFUSED, ENGINE_* and the like are not signed
    trusted = fetch_public_key(base_url, requests_mod)
    out["signature_ok"] = verify_report(result, trusted)
    if out["signature_ok"] and result.get("status") == "SUCCESS":
        out["download"] = download_artifact(base_url, api_key, result, trusted, dest_dir)
    return out
