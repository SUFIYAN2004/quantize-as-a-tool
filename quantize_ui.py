#!/usr/bin/env python3
"""Quantize-as-a-Tool: the interactive terminal app (human advisor + agent demo).

Install once:   pip install rich questionary requests
(optional)      pip install psutil      # nicer RAM detection

Put this file in the repository folder, next to advisor.py, memory.json,
verify_report.py and agent_client.py, then run:

    python quantize_ui.py                  # main menu (arrow keys + Enter)
    python quantize_ui.py --mode human     # laptop advisor only
    python quantize_ui.py --mode agent     # agent demo only
    python quantize_ui.py --mode both      # human, then agent

The recommendation part only reads memory.json. The parts that compress (human
mode's last step, and all of agent mode) talk to a running Quantize-as-a-Tool
service at QUANTIZE_URL (default http://127.0.0.1:8000). The API key is the key
of YOUR service, not an AI provider key.

Without a real terminal (or without questionary) the menus fall back to plain
numbered questions, so it still works when piped or redirected.
"""
import argparse
import copy
import getpass
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    from rich import box
    from rich.align import Align
    from rich.columns import Columns
    from rich.console import Console, Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:
    sys.exit("This app needs the 'rich' package.\nInstall it with:  pip install rich questionary requests")

try:
    import questionary
except ImportError:
    questionary = None

console = Console(highlight=False)
INTERACTIVE = bool(questionary) and sys.stdin.isatty() and sys.stdout.isatty()
QSTYLE = questionary.Style([
    ("qmark", "fg:#00d7ff bold"), ("question", "bold"), ("pointer", "fg:#00d7ff bold"),
    ("highlighted", "fg:#00d7ff bold"), ("selected", "fg:#5fd75f"), ("answer", "fg:#5fd75f bold"),
    ("instruction", "fg:#808080"),
]) if questionary else None

OTHER = "__other__"
DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"
LAPTOPS = [  # (label, RAM GB, GPU kind prefix, graphics memory GB)
    ("Entry laptop: 8 GB RAM, small NVIDIA GPU (2 GB)", 8, "NVIDIA", 2),
    ("Budget laptop: 8 GB RAM, no GPU", 8, "No GPU", 0),
    ("Everyday laptop: 16 GB RAM, Intel or AMD graphics", 16, "AMD", 2),
    ("Gaming laptop: 16 GB RAM, NVIDIA GPU (6 GB)", 16, "NVIDIA", 6),
    ("Workstation: 32 GB RAM, NVIDIA GPU (12 GB)", 32, "NVIDIA", 12),
]
BUDGET_HINTS = {5: "almost no visible loss", 10: "a good balance", 15: "smaller files, more loss"}
LEVEL_STYLE = {"ok": ("green", "GOOD FIT"), "warn": ("yellow", "HEADS UP"),
               "error": ("red", "WRONG FIT"), "info": ("cyan", "NOTE")}


class DemoStop(Exception):
    """A clean stop: show the reason and go back to the menu."""


# ---------------------------------------------------------------- prompts
def select(message, choices, default=None):
    """choices: list of (label, value). Returns the chosen value."""
    if INTERACTIVE:
        qc = [questionary.Choice(title=label, value=value) for label, value in choices]
        dflt = next((c for c in qc if default is not None and c.value == default), None)
        answer = questionary.select(message, choices=qc, default=dflt, style=QSTYLE, qmark=">",
                                    instruction="(arrow keys, then Enter)").unsafe_ask()
        return answer
    console.print(f"\n[bold]{escape(message)}[/bold]")
    default_idx = 0
    for i, (_, value) in enumerate(choices):
        if default is not None and value == default:
            default_idx = i
    for i, (label, _) in enumerate(choices, 1):
        mark = "  [dim](default)[/dim]" if i - 1 == default_idx else ""
        console.print(f"  {i}. {escape(label)}{mark}")
    while True:
        raw = input(f"  choose 1-{len(choices)} [{default_idx + 1}]: ").strip()
        if not raw:
            return choices[default_idx][1]
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1][1]
        console.print("[red]  Please type one of the numbers.[/red]")


def ask_text(message, default=""):
    if INTERACTIVE:
        return questionary.text(message, default=str(default), style=QSTYLE, qmark=">").unsafe_ask().strip()
    suffix = f" [{default}]" if default != "" else ""
    return input(f"{message}{suffix}: ").strip() or str(default)


def ask_password(message):
    if INTERACTIVE:
        return questionary.password(message, style=QSTYLE, qmark=">").unsafe_ask().strip()
    return getpass.getpass(message + " (hidden): ").strip()


def ask_confirm(message, default=True):
    if INTERACTIVE:
        return bool(questionary.confirm(message, default=default, style=QSTYLE, qmark=">").unsafe_ask())
    raw = input(f"{message} ({'Y/n' if default else 'y/N'}): ").strip().lower()
    return default if not raw else raw.startswith("y")


def ask_float(message, default, lo, hi):
    while True:
        raw = ask_text(f"{message} ({lo:g} to {hi:g})", f"{default:g}")
        try:
            value = float(raw)
        except ValueError:
            console.print("[red]Type a number.[/red]")
            continue
        if lo <= value <= hi:
            return value
        console.print(f"[red]Must be between {lo:g} and {hi:g}.[/red]")


def pause(args, msg="Press Enter for the next step"):
    if args.pause:
        input(f"\n  [{msg}] ")


# ---------------------------------------------------------------- small widgets
def header():
    title = Text("Quantize-as-a-Tool", style="bold cyan", justify="center")
    sub = Text("Model compression that AI agents can call, with an accuracy budget and proof.",
               style="dim", justify="center")
    console.print(Panel(Group(title, sub), box=box.DOUBLE, border_style="cyan", padding=(1, 2)))


def rich_table(rows, title=None):
    rows = list(rows or [])
    if not rows:
        return None
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    t = Table(title=title, title_justify="left", box=box.SIMPLE_HEAVY, header_style="bold", pad_edge=False)
    for k in cols:
        t.add_column(str(k), overflow="fold")
    for r in rows:
        cells = []
        for k in cols:
            v = r.get(k)
            s = escape("" if v is None else (f"{v:g}" if isinstance(v, float) else str(v)))
            if k == "Fits":
                s = f"[green]{s}[/]" if s.startswith("yes") else f"[red]{s}[/]"
            elif k == "Note" and s:
                s = f"[cyan]{s}[/]"
            cells.append(s)
        t.add_row(*cells)
    return t


def short(model_id):
    return str(model_id).split("/")[-1]


def fit_chart(advisor, advice):
    """Bars of weight size against the memory limit. Green fits, red does not."""
    limit = float(advice["limit_gb"])
    rows, seen = [], set()
    for r in advice["formats"]:
        label = f"{short(advice['model'])} {r['Format']}"
        rows.append((label, float(r["Size (GB)"])))
        seen.add(label)
    extra = 0
    for f in advice["fits"]:
        if f["model_id"] == advice["model"] or extra >= 4:
            continue
        label = f"{short(f['model_id'])} {advisor.format_name(f['engine'], f['config'])}"
        if label not in seen:
            rows.append((label, float(f["size_gb"])))
            seen.add(label)
            extra += 1
    rows = rows[:10]
    if not rows:
        return None
    width = 32
    scale = max([limit] + [s for _, s in rows]) or 1.0
    mark = min(width - 1, max(0, round(limit / scale * width) - 1))
    label_w = min(42, max(len(label) for label, _ in rows))
    out = Text()
    for label, size in rows:
        ok = size <= limit + 1e-9
        color = "green" if ok else "red"
        filled = max(1, round(size / scale * width))
        out.append(label[:label_w].ljust(label_w) + "  ")
        for i in range(width):
            if i == mark:
                out.append("|", style="bold yellow")
            elif i < filled:
                out.append("\u2588", style=color)
            else:
                out.append("\u2591", style="dim")
        out.append(f"  {size:>5g} GB  ", style=color)
        out.append("fits\n" if ok else "too big\n", style=f"bold {color}")
    return Panel(out, title=f"Does it fit? Yellow | marks your {limit:g} GB memory limit",
                 title_align="left", border_style="blue")


# ---------------------------------------------------------------- machine detection
def detect_ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2 ** 30, 1)
        if sys.platform == "darwin":
            return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2 ** 30, 1)
        with open("/proc/meminfo") as f:
            return round(int(f.readline().split()[1]) / 2 ** 20, 1)
    except Exception:
        return None


def detect_nvidia():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                      text=True, timeout=10)
        name, mem = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return name, round(float(mem) / 1024, 1)
    except Exception:
        return None


# ---------------------------------------------------------------- setup questions
def gpu_kind(advisor, prefix):
    for g in advisor.GPU_KINDS:
        if g.startswith(prefix):
            return g
    return advisor.GPU_KINDS[0]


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


def pick_laptop(advisor, ctx):
    choices = [("Detect this computer automatically", "detect")]
    choices += [(label, i) for i, (label, *_rest) in enumerate(LAPTOPS)]
    choices.append(("Enter my own numbers", "custom"))
    act = select("Step 1 of 4 - Which laptop will run the model?", choices, default="detect")
    if act == "detect":
        ram, nv = detect_ram_gb(), detect_nvidia()
        if ram is None:
            ram = ask_float("Could not read your RAM. How much RAM (GB)?", 16, 1, 512)
        if nv:
            gpu, vram = gpu_kind(advisor, "NVIDIA"), nv[1]
            console.print(f"  [green]Found:[/] {escape(nv[0])} with {vram:g} GB graphics memory")
        else:
            kind = select("No NVIDIA card found. What graphics does this computer have?",
                          [("Intel or AMD graphics", "AMD"), ("No graphics card worth using", "No GPU")],
                          default="AMD")
            gpu = gpu_kind(advisor, kind)
            vram = ask_float("Graphics memory (GB)", 2, 0, 128) if kind == "AMD" else 0.0
        ctx.update(ram=min(max(float(ram), 1.0), 512.0), gpu=gpu, vram=vram)
    elif act == "custom":
        ram = ask_float("RAM (GB)", 16, 1, 512)
        gpu = select("Graphics card", [(g, g) for g in advisor.GPU_KINDS], default=ctx["gpu"])
        vram = 0.0 if gpu == "No GPU" else ask_float("Graphics memory (GB)", 4, 0, 128)
        ctx.update(ram=ram, gpu=gpu, vram=vram)
    else:
        _label, ram, prefix, vram = LAPTOPS[act]
        ctx.update(ram=float(ram), gpu=gpu_kind(advisor, prefix), vram=float(vram))
    extra = "" if ctx["gpu"] == "No GPU" else f", {ctx['vram']:g} GB graphics memory"
    console.print(f"  [dim]Laptop:[/] {ctx['ram']:g} GB RAM, {escape(ctx['gpu'])}{extra}")


def pick_task(advisor, ctx):
    ctx["task"] = select("Step 2 of 4 - What will you use it for?",
                         [(t, t) for t in advisor.TASKS], default=ctx["task"])
    console.print(f"  [dim]Task:[/] {escape(ctx['task'])}")


def pick_budget(advisor, ctx):
    choices = []
    for name, value in advisor.PRESETS.items():
        hint = BUDGET_HINTS.get(int(value))
        choices.append((f"{name}  -  {hint}" if hint else name, float(value)))
    choices.append(("Custom percentage", "custom"))
    default = ctx["budget"] if any(v == ctx["budget"] for _, v in choices) else choices[0][1]
    pick = select("Step 3 of 4 - How much quality can you give up?", choices, default=default)
    ctx["budget"] = ask_float("Quality budget (%)", 10, 1, 30) if pick == "custom" else float(pick)
    console.print(f"  [dim]Quality budget:[/] {ctx['budget']:g}%")


def formats_of(memory, model):
    entry = memory.get(model) or {}
    names = []
    if entry.get("configs"):
        names.append("bitsandbytes")
    if (entry.get("gguf") or {}).get("configs"):
        names.append("GGUF")
    return ", ".join(names) or "not measured"


def pick_model(memory, ctx):
    measured = sorted(memory)
    choices = [(f"{m}   ({formats_of(memory, m)})", m) for m in measured]
    choices.append(("Other (type a Hugging Face model ID)", OTHER))
    default = ctx["model"] if ctx["model"] in measured else (DEFAULT_MODEL if DEFAULT_MODEL in measured else measured[0])
    pick = select("Step 4 of 4 - Which model do you have in mind?", choices, default=default)
    if pick == OTHER:
        pick = ""
        while not pick:
            pick = ask_text("Hugging Face model ID")
    ctx["model"] = pick
    console.print(f"  [dim]Model:[/] {escape(pick)}")


# ---------------------------------------------------------------- results
def show_results(advisor, advice):
    console.rule("[bold]Results")
    cards = [
        Panel(Align.center(Text(f"{advice['limit_gb']} GB", style="bold")), title="Memory for weights", border_style="blue"),
        Panel(Align.center(Text(f"{advice['budget_pct']:g}%", style="bold")), title="Quality budget", border_style="blue"),
        Panel(Align.center(Text(" + ".join(advisor.ENGINE_NAMES[e] for e in advice["engines"]), style="bold")),
              title="Formats", border_style="blue"),
    ]
    console.print(Columns(cards, equal=True, expand=True))
    console.print(f"[dim]Memory for the weights is an assumption: {escape(advice['limit_note'])}.[/]")
    for note in advice["engine_notes"]:
        console.print(f"[dim]{escape(note)}[/]")

    v = advice["verdict"]
    color, tag = LEVEL_STYLE.get(v["level"], ("cyan", "NOTE"))
    body = Text()
    body.append(f"{v['title']}.\n", style="bold")
    body.append(v["detail"])
    if advice["task_note"]:
        body.append("\n\n" + advice["task_note"], style="dim")
    console.print(Panel(body, title=f"[bold {color}]{tag}[/]", border_style=color, padding=(1, 2)))

    chart = fit_chart(advisor, advice)
    if chart:
        console.print(chart)
    if advice["same_model"]:
        console.print(rich_table(advice["same_model"], f"Options for {advice['model']}"))
    elif advice["formats"]:
        console.print(rich_table(advice["formats"], f"Every measured format of {advice['model']}"))
    if advice["others"]:
        console.print(rich_table(advice["others"], "Other measured models that fit"))
        console.print("[dim]Quality loss is each model against itself at full precision. "
                      "A smaller model can show a smaller loss and still be less capable.[/]")
    if advice["left_out"]:
        console.print(rich_table(advice["left_out"], "Left out, and why"))


def show_compress_result(out):
    r = out["result"]
    if out["signature_ok"] is None:
        console.print(Panel(f"The service answered [bold]{escape(str(r.get('status')))}[/]: "
                            f"{escape(str(r.get('detail') or r.get('flags')))}",
                            title="[bold red]NOT COMPRESSED[/]", border_style="red"))
        return
    if not out["signature_ok"]:
        console.print(Panel("The signed receipt did not verify. Do not use this result.",
                            title="[bold red]BAD SIGNATURE[/]", border_style="red"))
        return
    if r.get("status") != "SUCCESS":
        console.print(Panel(f"{escape(str(r.get('status')))}: the signature verified, but there is nothing to deploy. "
                            f"{escape(str(r.get('detail') or ''))}",
                            title="[bold yellow]NO RESULT[/]", border_style="yellow"))
        return
    stats = r.get("winner_stats") or {}
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    grid.add_row("Model", escape(str(r.get("model_id", ""))))
    grid.add_row("Format", escape(f"{r.get('winner')} ({r.get('engine')})" if r.get("engine") else str(r.get("winner"))))
    size, fp16 = stats.get("size_gb"), r.get("fp16_size_gb")
    if isinstance(size, (int, float)) and isinstance(fp16, (int, float)) and fp16:
        grid.add_row("Size", f"{fp16:g} GB  ->  [bold green]{size:g} GB[/]  ({round((1 - size / fp16) * 100)}% smaller)")
    elif isinstance(size, (int, float)):
        grid.add_row("Size", f"[bold green]{size:g} GB[/]")
    if isinstance(stats.get("ppl_increase_pct"), (int, float)):
        grid.add_row("Quality loss", f"{stats['ppl_increase_pct']:+.2f}% perplexity")
    grid.add_row("Signature", "[green]verified[/]")
    if r.get("artifact_sha256"):
        grid.add_row("Weights sha256", escape(str(r["artifact_sha256"])[:20]) + "...")
    d = out["download"]
    if d and d["status"] == "OK":
        grid.add_row("Downloaded", f"[green]{escape(str(d['path']))}[/]  (hash checked)")
    elif d:
        grid.add_row("Download", f"[red]failed: {escape(str(d['reason']))}[/]")
    console.print(Panel(grid, title="[bold green]COMPRESSED AND VERIFIED[/]", border_style="green", padding=(1, 2)))
    console.print(f"[dim]{escape(out['key_note'])}.[/]")


def get_key(args):
    key = args.key or os.environ.get("QUANTIZE_API_KEY")
    if not key and os.path.exists("/content/api_key.txt"):
        with open("/content/api_key.txt") as f:
            key = f.read().strip()
    if not key:
        key = ask_password("API key of your Quantize service")
    if not key:
        raise DemoStop("no API key given")
    args.key = key
    return key


def compress_flow(advisor, advice, args):
    console.rule("[bold]Compress it")
    fits = advice["fits"]
    labels = [(f"{f['model_id']}  |  {advisor.format_name(f['engine'], f['config'])}  |  "
               f"{f['size_gb']} GB, {f['ppl_increase_pct']:+.2f}%", i) for i, f in enumerate(fits)]
    option = fits[select("Which option do you want to compress?", labels, default=0)]
    call = (f'curl -X POST "$URL/jobs" -H "X-API-Key: $KEY" -H "Content-Type: application/json" '
            f'-d \'{{"model_id": "{option["model_id"]}", "accuracy_budget_pct": {advice["budget_pct"]:g}, '
            f'"engine": "{option["engine"]}"}}\'')
    console.print(Panel(Text(call, style="dim"), title="The same request, as an agent would send it",
                        title_align="left", border_style="dim"))
    if args.offline:
        console.print("[yellow]--offline: not calling the service.[/]")
        return
    if not ask_confirm("Compress with the service now?", True):
        return
    url = args.url.rstrip("/")
    key = get_key(args)
    started = time.time()
    try:
        with console.status(f"Contacting {escape(url)} ...") as status:
            def on_status(s):
                console.print(f"  [dim]{time.strftime('%H:%M:%S')}[/]  job: [bold]{escape(str(s))}[/]")
                status.update(f"Job {escape(str(s))} ... {int(time.time() - started)}s elapsed")

            out = advisor.compress_and_fetch(url, key, option, advice["budget_pct"], args.download_dir,
                                             on_status=on_status, poll=2 if args.fast else 10)
    except advisor.ServiceError as e:
        console.print(Panel(escape(str(e)), title="[bold red]SERVICE PROBLEM[/]", border_style="red"))
        return
    except Exception as e:  # noqa: BLE001 - show a clean message on camera instead of a traceback
        console.print(Panel(escape(f"{type(e).__name__}: {e}"), title="[bold red]SOMETHING WENT WRONG[/]",
                            border_style="red"))
        return
    show_compress_result(out)


def human_mode(args):
    advisor = load_advisor()
    memory = load_memory()
    console.print(Panel(
        "[bold]Which compressed model fits your laptop?[/]\n"
        "[dim]Every number comes from a measurement stored in memory.json. Quality loss is the perplexity "
        "increase against the same model at full precision. It is not a task benchmark.[/]",
        border_style="cyan", padding=(1, 2)))
    measured = sorted(memory)
    ctx = {"ram": 16.0, "gpu": gpu_kind(advisor, "AMD"), "vram": 2.0, "task": advisor.TASKS[0], "budget": 10.0,
           "model": DEFAULT_MODEL if DEFAULT_MODEL in measured else measured[0],
           "engine_pref": advisor.ENGINE_CHOICES[0], "override": 0.0}
    pick_laptop(advisor, ctx)
    pick_task(advisor, ctx)
    pick_budget(advisor, ctx)
    pick_model(memory, ctx)

    redraw = True
    while True:
        advice = advisor.advise(memory, ctx["model"], ctx["ram"], ctx["gpu"], ctx["vram"], ctx["budget"],
                                ctx["task"], ctx["engine_pref"], ctx["override"])
        if redraw:
            show_results(advisor, advice)
        redraw = True
        choices = []
        if advice["fits"]:
            choices.append(("Compress one of the options that fit", "compress"))
        choices += [("Try a different model", "model"),
                    ("Change my laptop, task or quality budget", "profile"),
                    ("Advanced: format family and memory limit", "advanced"),
                    ("Back to the main menu", "back")]
        act = select("What next?", choices, default=choices[0][1])
        if act == "compress":
            compress_flow(advisor, advice, args)
            redraw = False
        elif act == "model":
            pick_model(memory, ctx)
        elif act == "profile":
            pick_laptop(advisor, ctx)
            pick_task(advisor, ctx)
            pick_budget(advisor, ctx)
        elif act == "advanced":
            ctx["engine_pref"] = select("Format family", [(e, e) for e in advisor.ENGINE_CHOICES],
                                        default=ctx["engine_pref"])
            ctx["override"] = ask_float("Memory for weights in GB (0 = automatic)", ctx["override"], 0, 512)
        else:
            return


# ---------------------------------------------------------------- agent mode
def agent_says(msg):
    console.print(f"[bold magenta]agent>[/] {msg}")


def agent_mode(args):
    try:
        import requests
    except ImportError:
        raise DemoStop("the 'requests' package is missing: pip install requests")
    try:
        _agent_run(args, requests)
    except requests.RequestException as e:
        raise DemoStop(f"cannot talk to the service at {args.url}: {type(e).__name__}")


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

    console.print(Panel(
        f"[bold]Task:[/] deploy a chat model to a device with [bold]{max_gb:g} GB[/] for weights, "
        f"accepting at most [bold]{budget:g}%[/] perplexity loss.\n"
        "[dim]A scripted demo agent. It needs no AI provider key, only your service's key. "
        "It trusts nothing it cannot verify.[/]",
        title="[bold magenta]Agent mode[/]", border_style="magenta", padding=(1, 2)))

    trusted = args.trusted_key or os.environ.get("TRUSTED_PUBLIC_KEY")
    if not trusted:
        trusted = requests.get(f"{base}/public-key", timeout=30).json()["public_key"]
        console.print("[dim](demo only: trusting the key the service just advertised. "
                      "A real agent pins the key in advance.)[/]")
    pause(args)

    # 1. plan
    console.rule("[bold]1. Plan: what already fits?")
    agent_says(f"Which measured models fit {max_gb:g} GB and {budget:g}% loss? (cheap, no GPU)")
    with console.status("Asking /plan ..."):
        r = requests.post(f"{base}/plan", headers=headers, timeout=60,
                          json={"accuracy_budget_pct": budget, "max_size_gb": max_gb})
    if r.status_code != 200:
        raise DemoStop(f"/plan returned HTTP {r.status_code}")
    plan = r.json()
    if not verify_report(plan, trusted):
        raise DemoStop("the plan's signature is invalid, refusing to act on it")
    console.print("  [bold green]PASS[/]  plan received and signature verified")
    console.print(rich_table([{"Model": f["model_id"], "Format": f"{f.get('engine', '')} {f['config']}".strip(),
                               "Quality loss": f"+{f['ppl_increase_pct']}%", "Size": f"{f['size_gb']} GB"}
                              for f in plan["fits"]], "Fits the limits (best quality first)"))
    console.print(rich_table([{"Model": x["model_id"], "Why": x["reason"], "Detail": x["detail"]}
                              for x in plan["rejected"]], "Rejected"))
    pick = plan["recommended"]
    if not pick:
        raise DemoStop("no known model meets both limits")
    agent_says(f"I choose [bold green]{escape(pick['model_id'])}[/] as [bold green]{escape(pick['config'])}[/].")
    pause(args)

    # 2. job
    console.rule("[bold]2. Job: ask the service to produce it")
    body = {"model_id": pick["model_id"], "accuracy_budget_pct": budget}
    if pick.get("engine"):
        body["engine"] = pick["engine"]
    last, j = None, {}
    with console.status("Submitting job ...") as status:
        job = requests.post(f"{base}/jobs", headers=headers, timeout=60, json=body).json()
        if "job_id" not in job:
            raise DemoStop(f"the service did not accept the job: {job}")
        console.print(f"  [dim]job id[/] {escape(str(job['job_id']))}")
        for _ in range(max(1, int(1800 / interval))):  # up to ~30 minutes
            j = requests.get(f"{base}/jobs/{job['job_id']}", headers=headers, timeout=60).json()
            if j.get("status") != last:
                console.print(f"  [dim]{time.strftime('%H:%M:%S')}[/]  [bold]{escape(str(j.get('status')))}[/]")
                status.update(f"Job {escape(str(j.get('status')))} ...")
                last = j.get("status")
            if j.get("status") in ("DONE", "FAILED"):
                break
            time.sleep(interval)
    if j.get("status") != "DONE":
        raise DemoStop(f"job did not finish: {j.get('status')} {j.get('error')}")
    receipt = j["result"]
    pause(args)

    # 3. receipt checks
    console.rule("[bold]3. Receipt: verify before acting")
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
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold", pad_edge=False)
    t.add_column("Check")
    t.add_column("Result")
    for name, ok in checks.items():
        t.add_row(escape(name), "[bold green]PASS[/]" if ok else "[bold red]FAIL[/]")
    console.print(t)
    if not all(checks.values()):
        raise DemoStop("receipt failed a check, not deploying")
    console.print(Panel(
        f"[bold]Deploy {escape(receipt['model_id'])}[/]  ({escape(str(receipt['winner']))}, "
        f"+{stats['ppl_increase_pct']}%, {stats['size_gb']} GB)\n"
        f"[dim]artifact sha256 {escape(receipt['artifact_sha256'][:20])}...[/]",
        title="[bold green]DECISION[/]", border_style="green"))
    pause(args)

    # 4. forged receipt
    console.rule("[bold]4. Tamper check: edit the receipt")
    forged = copy.deepcopy(receipt)
    forged["winner_stats"]["size_gb"] = 0.3
    agent_says("Someone changes the size in the receipt to 0.3 GB. Would I still trust it?")
    accepted = verify_report(forged, trusted)
    console.print(f"  Forged receipt accepted?  [bold {'red' if accepted else 'green'}]{accepted}[/]   "
                  "[dim]<- must be False[/]")
    pause(args)

    # 5. download
    console.rule("[bold]5. Download and check the weights")
    with console.status("Downloading the artifact and checking its hash ..."):
        got = download_artifact(base, key, receipt, trusted, args.download_dir)
    if got["status"] != "OK":
        raise DemoStop(f"download failed: {got['reason']}")
    console.print(f"  [bold green]PASS[/]  {got['bytes'] / 1e6:.0f} MB in {escape(str(got['path']))}")
    console.print(f"  [bold green]PASS[/]  weights sha256 matches the receipt ({escape(got['artifact_sha256'][:16])}...)")
    pause(args)

    # 6. one changed byte
    console.rule("[bold]6. Tamper check: change one byte of the weights")
    names = sorted(n for n in os.listdir(got["path"]) if n.endswith((".safetensors", ".gguf")))
    caught = restored = None
    if not names:
        console.print("  [yellow]No .safetensors or .gguf file in the artifact folder, skipping.[/]")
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
        console.print(f"  One byte changed in {escape(names[0])}: caught?  "
                      f"[bold {'green' if caught else 'red'}]{caught}[/]   [dim]<- must be True[/]")
        console.print(f"  Byte restored, weights verify again?  [bold {'green' if restored else 'red'}]{restored}[/]")

    console.print()
    if not accepted and caught is not False and restored is not False:
        console.print(Panel("All checks passed. The agent acted only on what it could verify.",
                            title="[bold green]DONE[/]", border_style="green"))
    else:
        console.print(Panel("A tamper check did not behave as expected. Look above.",
                            title="[bold red]CHECK FAILED[/]", border_style="red"))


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
        console.print(Panel(escape(str(e)), title="[bold red]STOPPED[/]", border_style="red"))


def main_menu(args):
    while True:
        header()
        act = select("What do you want to do?", [
            ("Find a compressed model for my laptop", "human"),
            ("Watch an agent do it: plan, signed receipt, tamper checks", "agent"),
            ("Run both", "both"),
            ("Quit", "quit"),
        ], default="human")
        if act == "quit":
            return
        run_mode(act, args)


def main(argv=None):
    p = argparse.ArgumentParser(description="Quantize-as-a-Tool interactive terminal app.")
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
    p.add_argument("--pause", action="store_true", help="agent mode: wait for Enter between steps")
    p.add_argument("--offline", action="store_true", help="human mode: never call the service")
    args = p.parse_args(argv)
    try:
        if args.mode == "menu":
            main_menu(args)
        else:
            run_mode(args.mode, args)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[dim]Bye.[/]")


if __name__ == "__main__":
    main()
