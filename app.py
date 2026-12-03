"""Streamlit front end. Run it with:   streamlit run app.py

It turns a machine, a quality budget and a model choice into options taken from memory.json,
says plainly when a choice does not fit, and can ask a running service to do the compression.
"""
import json
import os

import streamlit as st

import advisor

HERE = os.path.dirname(os.path.abspath(__file__))
OTHER = "Other (type a Hugging Face ID)"

st.set_page_config(page_title="Quantize-as-a-Tool", layout="wide")
st.title("Which compressed model fits your laptop?")
st.caption("Every number comes from a measurement stored in this repository. Quality loss is the perplexity "
           "increase against the same model at full precision. It is not a task benchmark, and it cannot say "
           "that one model is better than another.")

with open(os.path.join(HERE, "memory.json"), encoding="utf-8") as f:
    memory = json.load(f)
measured = sorted(memory)
default = measured.index("Qwen/Qwen2.5-1.5B") if "Qwen/Qwen2.5-1.5B" in measured else 0

with st.form("inputs"):
    c1, c2, c3 = st.columns(3)
    with c1:
        pick = st.selectbox("Model", measured + [OTHER], index=default)
        typed = st.text_input("...or a Hugging Face model ID", value="")
        task = st.selectbox("What will you use it for?", advisor.TASKS)
    with c2:
        ram = st.number_input("RAM (GB)", min_value=1.0, max_value=512.0, value=16.0, step=1.0)
        gpu = st.selectbox("Graphics card", advisor.GPU_KINDS, index=2)
        vram = st.number_input("Graphics memory (GB)", min_value=0.0, max_value=128.0, value=4.0, step=1.0)
    with c3:
        preset = st.radio("Quality you can give up", list(advisor.PRESETS) + ["Custom"], index=1)
        custom = st.slider("Custom budget (%)", 1.0, 30.0, 10.0, 0.5)
        engine_pref = st.selectbox("Format family", advisor.ENGINE_CHOICES)
        override = st.number_input("Memory for weights (GB, 0 = automatic)", min_value=0.0, max_value=512.0,
                                   value=0.0, step=0.5)
    submitted = st.form_submit_button("Get recommendation")

if submitted:
    model = typed.strip() or pick
    if model == OTHER:
        st.warning("Type a Hugging Face model ID in the box above.")
    else:
        budget = custom if preset == "Custom" else advisor.PRESETS[preset]
        st.session_state["advice"] = advisor.advise(memory, model, ram, gpu, vram, budget, task, engine_pref, override)

advice = st.session_state.get("advice")
if advice:
    st.subheader("Your machine")
    m1, m2, m3 = st.columns(3)
    m1.metric("Memory for the weights", f"{advice['limit_gb']} GB")
    m2.metric("Quality budget", f"{advice['budget_pct']:g}%")
    m3.metric("Format families", " + ".join(advisor.ENGINE_NAMES[e] for e in advice["engines"]))
    st.caption("Memory for the weights is an assumption: " + advice["limit_note"] + ".")
    for note in advice["engine_notes"]:
        st.caption(note)

    v = advice["verdict"]
    {"ok": st.success, "warn": st.warning, "error": st.error, "info": st.info}[v["level"]](
        f"**{v['title']}.** {v['detail']}")
    if advice["task_note"]:
        st.caption(advice["task_note"])

    if advice["same_model"]:
        st.subheader(f"Options for {advice['model']}")
        st.dataframe(advice["same_model"], hide_index=True)
    if advice["formats"]:
        with st.expander("Every measured format of this model"):
            st.dataframe(advice["formats"], hide_index=True)
    if advice["others"]:
        st.subheader("Other measured models that fit")
        st.dataframe(advice["others"], hide_index=True)
        st.caption("Quality loss is each model against itself at full precision. A smaller model can show a "
                   "smaller loss and still be less capable.")
    if advice["left_out"]:
        with st.expander("Left out, and why"):
            st.dataframe(advice["left_out"], hide_index=True)

    st.subheader("Compress it")
    if not advice["fits"]:
        st.info("Nothing measured fits these limits. Raise the quality budget or the memory.")
    else:
        labels = [f"{f['model_id']} | {advisor.format_name(f['engine'], f['config'])} | "
                  f"{f['size_gb']} GB, {f['ppl_increase_pct']:+.2f}%" for f in advice["fits"]]
        choice = st.selectbox("Option", labels, index=0)
        option = advice["fits"][labels.index(choice)]
        url = st.text_input("Service URL (a running Quantize-as-a-Tool service)", value=os.environ.get("QUANTIZE_URL", ""))
        key = st.text_input("API key", value=os.environ.get("QUANTIZE_API_KEY", ""), type="password")
        st.code(f'curl -X POST "$URL/jobs" -H "X-API-Key: $KEY" -H "Content-Type: application/json" '
                f'-d \'{{"model_id": "{option["model_id"]}", "accuracy_budget_pct": {advice["budget_pct"]:g}, '
                f'"engine": "{option["engine"]}"}}\'', language="bash")
        if st.button("Compress with the service"):
            if not url or not key:
                st.warning("Enter the service URL and the API key first.")
            else:
                status = st.empty()
                try:
                    out = advisor.compress_and_fetch(url, key, option, advice["budget_pct"], "downloads",
                                                     on_status=lambda s: status.text(f"Job: {s}"))
                except advisor.ServiceError as e:
                    st.error(str(e))
                else:
                    r = out["result"]
                    if out["signature_ok"] is None:
                        st.error(f"The service answered {r.get('status')}: {r.get('detail') or r.get('flags')}")
                    elif not out["signature_ok"]:
                        st.error("The signed receipt did not verify. Do not use this result.")
                    else:
                        st.success(f"{r['status']}: {r.get('winner')} ({r.get('engine')}). Signature verified. "
                                   f"{out['key_note']}.")
                        d = out["download"]
                        if d and d["status"] == "OK":
                            st.success(f"Downloaded and checked against the signed hash: {d['path']}")
                        elif d:
                            st.error("Download failed: " + d["reason"])
