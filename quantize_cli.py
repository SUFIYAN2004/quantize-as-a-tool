#!/usr/bin/env python3
"""Quantize-as-a-Tool terminal demo: the Streamlit advisor and the agent demo in one file.

Put this file in the repository folder, next to advisor.py, memory.json,
verify_report.py and agent_client.py, then run:

    python quantize_cli.py                       # menu
    python quantize_cli.py --mode human          # laptop advisor only
    python quantize_cli.py --mode agent          # agent demo only
    python quantize_cli.py --mode both --pause   # human, then agent; Enter between steps

The recommendation part (human mode) only reads memory.json, so it works with no
service running. The parts that compress (the last step of human mode, and the
whole of agent mode) talk to a running Quantize-as-a-Tool service. Start it the
way you already do and point QUANTIZE_URL (or --url) at it. The API key is the
key of YOUR service, not an AI provider key.

Settings (flags or environment variables, all optional):
  --url / QUANTIZE_URL            default http://127.0.0.1:8000
  --key / QUANTIZE_API_KEY        asked for (hidden) if missing
  --trusted-key / TRUSTED_PUBLIC_KEY   pin the signing key in advance
  --budget / BUDGET_PCT           agent mode, default 8
  --max-gb / MAX_SIZE_GB          agent mode, default 1.0
  --download-dir / DOWNLOAD_DIR   default ./downloads
"""
import argparse
import copy
import getpass
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

OTHER = "Other (type a Hugging Face ID)"
DEFAULT_URL = "http://127.0.0.1:8000"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
if os.name == "nt":
    os.system("")  # switches on ANSI colours in the Windows terminal


# ---------------------------------------------------------------- display helpers
def _c(code, text):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else str(text)


def bold(t): return _c("1", t)
def dim(t): return _c("2", t)
def red(t): return _c("31", t)
def green(t): return _c("32", t)
def yellow(t): return _c("33", t)
def cyan(t): return _c("36", t)


class DemoStop(Exception):
    """A clean stop: print the reason and go back to the menu."""


def say(msg=""):
    print(msg, flush=True)


def banner(title, sub=""):
    line = "=" * 72
    say()
    say(cyan(line))
    say(cyan(bold("  " + title)))
    if sub:
        say(dim("  " + sub))
    say(cyan(line))


def step(title):
    say()
    say(bold(cyan(">> " + title)))


def ask(prompt, default=None):
    suffix = f" [{default}]" if default not in (None, "") else ""
    text = input(f"{bold('?')} {prompt}{suffix}: ").strip()
    return text or (default if default is not None else "")


def choose(prompt, options, default=0):
    """Numbered menu. Returns the chosen index."""
    say(f"{bold('?')} {prompt}")
    for i, option in enumerate(options, 1):
        mark = "  (default)" if i - 1 == default else ""
        say(f"   {i}. {option}{dim(mark)}")
    while True:
        raw = input(f"   choose 1-{len(options)} [{default + 1}]: ").strip()
        if not raw:
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        say(red("   Please type one of the numbers."))


def ask_float(prompt, default, lo, hi):
    while True:
        raw = ask(f"{prompt} ({lo:g} to {hi:g})", f"{default:g}")
        try:
            value = float(raw)
        except ValueError:
            say(red("   Type a number."))
            continue
        if lo <= value <= hi:
            return value
        say(red(f"   Must be between {lo:g} and {hi:g}."))


def confirm(prompt, default=False):
    return ask(prompt + " (y/n)", "y" if default else "n").lower().startswith("y")


def pause(args, msg="Press Enter for the next step"):
    if args.pause:
        input(dim(f"\n   [{msg}] "))


def table(rows):
    rows = list(rows or [])
    if not rows:
        say(dim("   (none)"))
        return
    if not isinstance(rows[0], dict):
        for r in rows:
            say("   " + str(r))
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:g}"
        if isinstance(v, (list, tuple)):
            return ", ".join(map(str, v))
        s = "" if v is None else str(v)
        return s if len(s) <= 46 else s[:43] + "..."

    cells = [[fmt(r.get(k)) for k in cols] for r in rows]
    widths = [max([len(str(k))] + [len(row[i]) for row in cells]) for i, k in enumerate(cols)]
    say("   " + bold("  ".join(str(k).ljust(w) for k, w in zip(cols, widths))))
    say("   " + dim("  ".join("-" * w for w in widths)))
    for row in cells:
        say("   " + "  ".join(v.ljust(w) for v, w in zip(row, widths)))


def get_key(args):
    key = args.key or os.environ.get("QUANTIZE_API_KEY")
    if not key and os.path.exists("/content/api_key.txt"):
        with open("/content/api_key.txt") as f:
            key = f.read().strip()
    if not key:
        key = getpass.getpass("? API key of your Quantize service (hidden): ").strip()
    if not key:
        raise DemoStop("no API key given")
    args.key = key
    return key


# ---------------------------------------------------------------- human mode
LEVELS = {"ok": (green, "OK"), "warn": (yellow, "WARNING"), "error": (red, "ERROR"), "info": (cyan, "INFO")}


def load_advisor():
    try:
        import advisor
    except ImportError as e:
        raise DemoStop(f"could not import advisor.py ({e}). Run this file from the repository folder.")
    return advisor


def load_memory():
    path = os.path.join(HERE, "memory.json")
    if not os.path.exists(path):
        raise DemoStop("memory.json not found next to this file")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def human_mode(args):
    advisor = load_advisor()
    memory = load_memory()
    measured = sorted(memory)

    banner("Which compressed model fits your laptop?",
           "Every number comes from a measurement stored in memory.json.")
    say(dim("   Quality loss is the perplexity increase against the same model at full precision."))
    say(dim("   It is not a task benchmark, and it cannot say one model is better than another."))
    say()

    default = measured.index("Qwen/Qwen2.5-1.5B") if "Qwen/Qwen2.5-1.5B" in measured else 0
    options = measured + [OTHER]
    picked = options[choose("Model", options, default)]
    if picked == OTHER:
        model = ""
        while not model:
            model = ask("Hugging Face model ID")
    else:
        model = picked
    say()

    tasks = list(advisor.TASKS)
    task = tasks[choose("What will you use it for?", tasks, 0)]
    say()
    ram = ask_float("RAM (GB)", 16, 1, 512)
    gpus = list(advisor.GPU_KINDS)
    say()
    gpu = gpus[choose("Graphics card", gpus, 2 if len(gpus) > 2 else 0)]
    vram = ask_float("Graphics memory (GB)", 4, 0, 128)
    say()
    preset_names = list(advisor.PRESETS)
    labels = preset_names + ["Custom"]  # the names already carry their percentage
    p_idx = choose("Quality you can give up", labels, 1 if len(labels) > 1 else 0)
    if p_idx == len(preset_names):
        budget = ask_float("Custom budget (%)", 10, 1, 30)
    else:
        budget = advisor.PRESETS[preset_names[p_idx]]
    say()
    engines = list(advisor.ENGINE_CHOICES)
    engine_pref = engines[choose("Format family", engines, 0)]
    override = ask_float("Memory for weights in GB (0 = automatic)", 0, 0, 512)

    advice = advisor.advise(memory, model, ram, gpu, vram, budget, task, engine_pref, override)
    pause(args, "Press Enter to see the recommendation")
    show_advice(advisor, advice)
    pause(args, "Press Enter to continue to compression")
    compress_flow(advisor, advice, args)


def show_advice(advisor, advice):
    banner("Your machine")
    say(f"   Memory for the weights : {bold(str(advice['limit_gb']) + ' GB')}")
    say(f"   Quality budget         : {bold(format(advice['budget_pct'], 'g') + '%')}")
    say(f"   Format families        : {bold(' + '.join(advisor.ENGINE_NAMES[e] for e in advice['engines']))}")
    say(dim("   Memory for the weights is an assumption: " + advice["limit_note"] + "."))
    for note in advice["engine_notes"]:
        say(dim("   " + note))

    v = advice["verdict"]
    paint, tag = LEVELS.get(v["level"], (cyan, "INFO"))
    say()
    say("   " + paint(bold(f"[{tag}] {v['title']}.")))
    say("   " + v["detail"])
    if advice["task_note"]:
        say(dim("   " + advice["task_note"]))

    if advice["same_model"]:
        step(f"Options for {advice['model']}")
        table(advice["same_model"])
    if advice["formats"]:
        step("Every measured format of this model")
        table(advice["formats"])
    if advice["others"]:
        step("Other measured models that fit")
        table(advice["others"])
        say(dim("   Quality loss is each model against itself at full precision. A smaller model can show a"))
        say(dim("   smaller loss and still be less capable."))
    if advice["left_out"]:
        step("Left out, and why")
        table(advice["left_out"])


def compress_flow(advisor, advice, args):
    banner("Compress it")
    if not advice["fits"]:
        say(cyan("   Nothing measured fits these limits. Raise the quality budget or the memory."))
        return
    labels = [f"{f['model_id']} | {advisor.format_name(f['engine'], f['config'])} | "
              f"{f['size_gb']} GB, {f['ppl_increase_pct']:+.2f}%" for f in advice["fits"]]
    option = advice["fits"][choose("Option", labels, 0)]
    say()
    say(dim("   The same request as a command:"))
    say(dim(f'   curl -X POST "$URL/jobs" -H "X-API-Key: $KEY" -H "Content-Type: application/json" '
            f'-d \'{{"model_id": "{option["model_id"]}", "accuracy_budget_pct": {advice["budget_pct"]:g}, '
            f'"engine": "{option["engine"]}"}}\''))
    if args.offline:
        say(yellow("\n   --offline: not calling the service."))
        return
    say()
    if not confirm("Compress with the service now?", False):
        return
    url = args.url.rstrip("/")
    key = get_key(args)
    say(f"   Service: {url}")
    last = {"s": None}

    def on_status(s):
        if s != last["s"]:
            say(f"   {time.strftime('%H:%M:%S')}  Job: {s}")
            last["s"] = s

    try:
        out = advisor.compress_and_fetch(url, key, option, advice["budget_pct"], args.download_dir,
                                         on_status=on_status, poll=2 if args.fast else 10)
    except advisor.ServiceError as e:
        raise DemoStop(str(e))
    r = out["result"]
    say()
    if out["signature_ok"] is None:
        say(red(f"   The service answered {r.get('status')}: {r.get('detail') or r.get('flags')}"))
    elif not out["signature_ok"]:
        say(red("   The signed receipt did not verify. Do not use this result."))
    elif r.get("status") != "SUCCESS":
        say(yellow(f"   {r.get('status')}: the signature verified, but there is nothing to deploy. "
                   f"{r.get('detail') or ''}"))
    else:
        say(green(f"   {r['status']}: {r.get('winner')} ({r.get('engine')}). "
                  f"Signature verified. {out['key_note']}."))
        d = out["download"]
        if d and d["status"] == "OK":
            say(green(f"   Downloaded and checked against the signed hash: {d['path']}"))
        elif d:
            say(red("   Download failed: " + d["reason"]))


# ---------------------------------------------------------------- agent mode
def agent_mode(args):
    try:
        import requests
    except ImportError:
        raise DemoStop("the 'requests' package is missing: pip install requests")
    try:
        _agent_run(args, requests)
    except requests.RequestException as e:
        raise DemoStop(f"cannot talk to the service at {args.url}: {e}")


def _agent_run(args, requests):
    try:
        from agent_client import download_artifact
        from verify_report import verify_artifact_folder, verify_report
    except ImportError as e:
        raise DemoStop(f"missing {e.name}.py. Run this file from the repository folder.")

    base = args.url.rstrip("/")
    key = get_key(args)
    headers = {"X-API-Key": key}
    budget, max_gb = args.budget, args.max_gb
    interval = 2 if args.fast else 10

    banner("Agent mode", "An agent picks a model for a constrained device and checks signed receipts")
    say(f"   TASK: deploy a chat model to a device with {bold(format(max_gb, 'g') + ' GB')} for weights,")
    say(f"         at most {bold(format(budget, 'g') + '%')} perplexity loss.")

    trusted = args.trusted_key or os.environ.get("TRUSTED_PUBLIC_KEY")
    if not trusted:
        trusted = requests.get(f"{base}/public-key", timeout=30).json()["public_key"]
        say(dim("   (demo only: trusting the key the service just advertised. "
                "A real agent pins the key in advance.)"))
    pause(args)

    # 1. plan
    step("1. Ask the service what fits (from the measurement cache, no GPU)")
    r = requests.post(f"{base}/plan", headers=headers, timeout=60,
                      json={"accuracy_budget_pct": budget, "max_size_gb": max_gb})
    if r.status_code != 200:
        raise DemoStop(f"/plan returned HTTP {r.status_code}")
    plan = r.json()
    if not verify_report(plan, trusted):
        raise DemoStop("the plan's signature is invalid, refusing to act on it")
    say(green("   Plan received and signature verified."))
    say()
    say(bold("   Fits the limits (best quality first):"))
    for f in plan["fits"]:
        say(f"     {f['model_id']:<38} {f['config']:<17} +{f['ppl_increase_pct']}%  {f['size_gb']} GB")
    say()
    say(bold("   Rejected:"))
    for x in plan["rejected"]:
        say(f"     {x['model_id']:<38} {x['reason']:<12} {x['detail']}")
    pick = plan["recommended"]
    if not pick:
        raise DemoStop("no known model meets both limits")
    say()
    say(f"   {bold('Choice:')} {green(pick['model_id'])} as {green(pick['config'])}")
    pause(args)

    # 3. job
    step("2. Submit the job and poll it")
    body = {"model_id": pick["model_id"], "accuracy_budget_pct": budget}
    if pick.get("engine"):
        body["engine"] = pick["engine"]
    job = requests.post(f"{base}/jobs", headers=headers, timeout=60, json=body).json()
    if "job_id" not in job:
        raise DemoStop(f"the service did not accept the job: {job}")
    say(f"   Job submitted: {job['job_id']}")
    last, j = None, {}
    for _ in range(max(1, int(1800 / interval))):  # up to ~30 minutes
        j = requests.get(f"{base}/jobs/{job['job_id']}", headers=headers, timeout=60).json()
        if j.get("status") != last:
            say(f"   {time.strftime('%H:%M:%S')}  {j.get('status')}")
            last = j.get("status")
        if j.get("status") in ("DONE", "FAILED"):
            break
        time.sleep(interval)
    if j.get("status") != "DONE":
        raise DemoStop(f"job did not finish: {j.get('status')} {j.get('error')}")
    receipt = j["result"]
    pause(args)

    # 4. receipt checks
    step("3. Check the signed receipt before acting")
    stats = receipt.get("winner_stats") or {}
    checks = {
        "status is SUCCESS": receipt.get("status") == "SUCCESS",
        "signature valid": verify_report(receipt, trusted),
        "same model as requested": receipt.get("model_id") == pick["model_id"],
        f"quality loss within {budget:g}%": stats.get("ppl_increase_pct", 1e9) <= budget,
        f"size within {max_gb:g} GB": stats.get("size_gb", 1e9) <= max_gb,
        "artifact hash present": bool(receipt.get("artifact_sha256")),
        "artifact id present": bool(receipt.get("artifact_id")),
    }
    for name, ok in checks.items():
        say("     " + (green("[x] ") if ok else red("[ ] ")) + name)
    if not all(checks.values()):
        raise DemoStop("receipt failed a check, not deploying")
    say()
    say(bold(green(f"   DECISION: deploy {receipt['model_id']} ({receipt['winner']}, "
                   f"+{stats['ppl_increase_pct']}%, {stats['size_gb']} GB)")))
    say(f"             artifact sha256 {receipt['artifact_sha256'][:16]}...")
    pause(args)

    # 5. tamper check
    step("4. Tamper check: edit the receipt")
    forged = copy.deepcopy(receipt)
    forged["winner_stats"]["size_gb"] = 0.3
    accepted = verify_report(forged, trusted)
    say(f"   Forged receipt (size edited to 0.3 GB) accepted? "
        f"{(red if accepted else green)(str(accepted))}   <- must be False")
    pause(args)

    # 6. download and verify
    step("5. Download the artifact and check it against the signed hash")
    got = download_artifact(base, key, receipt, trusted, args.download_dir)
    if got["status"] != "OK":
        raise DemoStop(f"download failed: {got['reason']}")
    say(green(f"   OK: {got['bytes'] / 1e6:.0f} MB into {got['path']}"))
    say(f"   weights sha256 matches the receipt: {got['artifact_sha256'][:16]}...")
    pause(args)

    # 7. one changed byte
    step("6. Tamper check: change one byte of the downloaded weights")
    names = sorted(n for n in os.listdir(got["path"]) if n.endswith((".safetensors", ".gguf")))
    if not names:
        say(yellow("   No .safetensors or .gguf file found in the artifact folder, skipping."))
        caught = restored = None
    else:
        weights = os.path.join(got["path"], names[0])
        with open(weights, "r+b") as f:
            original = f.read(1)
            f.seek(0)
            f.write(bytes([original[0] ^ 1]))
        try:
            caught = not verify_artifact_folder(got["path"], receipt, trusted)
        finally:
            with open(weights, "r+b") as f:
                f.write(original)
        restored = verify_artifact_folder(got["path"], receipt, trusted)
        say(f"   One byte changed in {names[0]}: caught? "
            f"{(green if caught else red)(str(caught))}   <- must be True")
        say(f"   Byte restored, weights verify again? {(green if restored else red)(str(restored))}")

    say()
    if not accepted and caught is not False and restored is not False:
        say(bold(green("   All checks passed. The agent trusted only what it could verify.")))
    else:
        say(bold(red("   A tamper check did not behave as expected. Look above.")))


# ---------------------------------------------------------------- entry point
def run_mode(mode, args):
    try:
        if mode in ("human", "both"):
            human_mode(args)
        if mode == "both":
            pause(args, "Press Enter to continue to agent mode")
        if mode in ("agent", "both"):
            agent_mode(args)
    except DemoStop as e:
        say(red(f"\nSTOP: {e}"))


def menu(args):
    while True:
        banner("Quantize-as-a-Tool", "Model compression that AI agents can call, with an accuracy budget and proof.")
        say("   1  Human mode   (which compressed model fits my laptop?)")
        say("   2  Agent mode   (plan, signed receipt, tamper checks)")
        say("   3  Both         (human, then agent)")
        say("   q  Quit")
        say()
        raw = input(f"{bold('?')} Choose: ").strip().lower()
        mode = {"1": "human", "2": "agent", "3": "both"}.get(raw)
        if raw in ("q", "quit", "exit"):
            return
        if mode:
            run_mode(mode, args)
        else:
            say(red("Type 1, 2, 3 or q."))


def main(argv=None):
    global USE_COLOR
    p = argparse.ArgumentParser(description="Quantize-as-a-Tool terminal demo (human advisor + agent demo).")
    p.add_argument("--mode", choices=["menu", "human", "agent", "both"], default="menu")
    p.add_argument("--url", default=os.environ.get("QUANTIZE_URL", DEFAULT_URL))
    p.add_argument("--key", default=None, help="API key of your service (or QUANTIZE_API_KEY)")
    p.add_argument("--trusted-key", default=None, help="pinned public key (or TRUSTED_PUBLIC_KEY)")
    p.add_argument("--budget", type=float, default=float(os.environ.get("BUDGET_PCT", 8.0)),
                   help="agent mode: allowed perplexity loss in percent")
    p.add_argument("--max-gb", type=float, default=float(os.environ.get("MAX_SIZE_GB", 1.0)),
                   help="agent mode: memory for weights in GB")
    p.add_argument("--download-dir", default=os.environ.get(
        "DOWNLOAD_DIR", "/content/downloads" if os.path.isdir("/content") else "downloads"))
    p.add_argument("--fast", action="store_true", help="poll the job every 2 s instead of 10 s")
    p.add_argument("--pause", action="store_true", help="wait for Enter between steps (handy while recording)")
    p.add_argument("--offline", action="store_true", help="human mode: show the recommendation, never call the service")
    p.add_argument("--no-color", action="store_true")
    args = p.parse_args(argv)
    if args.no_color:
        USE_COLOR = False
    try:
        if args.mode == "menu":
            menu(args)
        else:
            run_mode(args.mode, args)
    except (KeyboardInterrupt, EOFError):
        say(dim("\nBye."))


if __name__ == "__main__":
    main()
