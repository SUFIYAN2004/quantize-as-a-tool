"""The frontend: advice logic against the real measurements, the service flow against a fake service,
and app.py run end to end against a stand-in for Streamlit."""
import json
import os
import runpy
import shutil
import sys
import tempfile
import unittest

import tests  # noqa: F401
import advisor
from tests.fake_service import API_KEY, FakeService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "memory.json"), encoding="utf-8") as _f:
    MEMORY = json.load(_f)

AMD = "AMD or Intel (Vulkan)"


def advise(model="Qwen/Qwen2.5-1.5B", ram=16, gpu=AMD, vram=4, budget=10.0, task="General",
           pref=advisor.ENGINE_CHOICES[0], override=0.0):
    return advisor.advise(MEMORY, model, ram, gpu, vram, budget, task, pref, override)


class Machine(unittest.TestCase):
    def test_memory_for_weights(self):
        self.assertEqual(advisor.weights_memory_gb(16, AMD, 4)[0], 2.8)
        self.assertIn("70%", advisor.weights_memory_gb(16, AMD, 4)[1])
        self.assertEqual(advisor.weights_memory_gb(16, "No GPU", 0)[0], 5.6)
        self.assertEqual(advisor.weights_memory_gb(16, "NVIDIA", 8)[0], 5.6)
        self.assertEqual(advisor.weights_memory_gb(16, AMD, 4, 3.0), (3.0, "set by you (3 GB)"))
        self.assertEqual(advisor.weights_memory_gb(16, AMD, 0)[0], 5.6)           # a GPU with no memory given

    def test_engines(self):
        decide, gguf, bnb = advisor.ENGINE_CHOICES
        self.assertEqual(advisor.allowed_engines("NVIDIA", decide)[0], ["gguf", "bitsandbytes"])
        self.assertEqual(advisor.allowed_engines(AMD, decide)[0], ["gguf"])
        self.assertTrue(advisor.allowed_engines(AMD, decide)[1])                   # says why bitsandbytes is left out
        self.assertEqual(advisor.allowed_engines("NVIDIA", gguf)[0], ["gguf"])
        self.assertEqual(advisor.allowed_engines("NVIDIA", bnb)[0], ["bitsandbytes"])
        engines, notes = advisor.allowed_engines("No GPU", bnb)
        self.assertEqual(engines, ["gguf"])
        self.assertTrue(any("Showing GGUF instead" in n for n in notes))

    def test_presets(self):
        self.assertEqual(list(advisor.PRESETS.values()), [5.0, 10.0, 15.0])


class Advice(unittest.TestCase):
    def test_a_model_that_fits(self):
        a = advise()
        self.assertEqual(a["limit_gb"], 2.8)
        self.assertEqual(a["engines"], ["gguf"])
        self.assertEqual(a["verdict"]["level"], "ok")
        self.assertEqual([r["Format"] for r in a["same_model"]], ["GGUF Q4_K_M"])
        self.assertEqual(a["same_model"][0]["Size (GB)"], 0.986)
        self.assertEqual(a["same_model"][0]["Quality loss"], "+3.17%")
        self.assertTrue(a["others"])

    def test_every_measured_format_is_listed_with_its_reason(self):
        rows = {r["Format"]: r for r in advise()["formats"]}
        self.assertEqual(set(rows), {"GGUF Q3_K_M", "GGUF Q4_K_M", "GGUF Q5_K_M", "GGUF Q8_0"})
        self.assertEqual(rows["GGUF Q4_K_M"]["Fits"], "yes")
        self.assertIn("over your quality budget", rows["GGUF Q3_K_M"]["Fits"])
        self.assertEqual(list(r["Size (GB)"] for r in advise()["formats"]), sorted(r["Size (GB)"] for r in advise()["formats"]))

    def test_nvidia_adds_bitsandbytes_and_the_rows_are_tagged(self):
        a = advise(gpu="NVIDIA", vram=8)
        self.assertEqual({r["Format"] for r in a["same_model"]}, {"GGUF Q4_K_M", "bitsandbytes NF4"})
        notes = " ".join(r["Note"] for r in a["same_model"])
        self.assertIn("lowest quality loss", notes)
        self.assertIn("smallest", notes)

    def test_a_model_only_measured_with_an_engine_you_cannot_use(self):
        v = advise("microsoft/phi-2")["verdict"]
        self.assertEqual(v["level"], "info")
        self.assertIn("only measured with bitsandbytes", v["title"])

    def test_an_unmeasured_model(self):
        a = advise("someone/new-model-1B")
        self.assertEqual(a["verdict"]["level"], "info")
        self.assertIn("no measurements", a["verdict"]["title"])
        self.assertTrue(a["others"])
        self.assertEqual(a["same_model"], [])

    def test_a_model_that_is_too_big(self):
        a = advise(override=0.5)
        self.assertEqual(a["verdict"]["level"], "error")
        self.assertIn("too big", a["verdict"]["title"])
        self.assertEqual([r["Model"] for r in a["others"]], ["Qwen/Qwen2.5-0.5B"])      # the only measured model under 0.5 GB

    def test_a_model_over_the_quality_budget(self):
        a = advise("allenai/OLMo-1B-hf", gpu="NVIDIA", vram=8, budget=5.0, pref=advisor.ENGINE_CHOICES[2])
        self.assertEqual(a["verdict"]["level"], "warn")
        self.assertIn("+7.21%", a["verdict"]["detail"])

    def test_task_notes_are_honest_about_what_is_measured(self):
        coding = advise(task="Coding")["task_note"]
        self.assertIn("Qwen/Qwen2.5-Coder-1.5B", coding)
        self.assertIn("preference, not a measured result", coding)
        self.assertIn("no writing benchmark", advise(task="Writing")["task_note"])
        self.assertEqual(advise(task="General")["task_note"], "")

    def test_nothing_is_left_out_for_lack_of_data_only(self):
        for row in advise()["left_out"]:
            self.assertNotEqual(row["Why"], "not measured")

    def test_every_suggestion_respects_the_limits(self):
        for budget in (2.0, 5.0, 10.0, 15.0, 30.0):
            for limit in (0.3, 0.6, 1.0, 2.0, 5.0):
                a = advise(gpu="NVIDIA", vram=8, budget=budget, override=limit)
                for f in a["fits"]:
                    self.assertLessEqual(f["size_gb"], limit)
                    self.assertLessEqual(f["ppl_increase_pct"], budget)
                self.assertEqual(a["limit_gb"], limit)


class ServiceFlow(unittest.TestCase):
    def setUp(self):
        self.fs = FakeService().start()
        self.addCleanup(self.fs.stop)
        self.dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dest, True)
        self.option = {"model_id": "Qwen/Qwen2.5-0.5B", "engine": "gguf"}

    def run_it(self, key=API_KEY, **kw):
        return advisor.compress_and_fetch(self.fs.url, key, self.option, 10.0, self.dest, sleep=lambda s: None, **kw)

    def test_full_flow(self):
        seen = []
        out = self.run_it(on_status=seen.append)
        self.assertEqual(out["result"]["status"], "SUCCESS")
        self.assertTrue(out["signature_ok"])
        self.assertEqual(out["download"]["status"], "OK")
        self.assertEqual(seen, ["DONE"])
        body = [b for p, b in self.fs.bodies if p == "/jobs"][-1]
        self.assertEqual((body["model_id"], body["engine"], body["accuracy_budget_pct"]),
                         ("Qwen/Qwen2.5-0.5B", "gguf", 10.0))

    def test_corrupted_download(self):
        self.fs.corrupt = True
        out = self.run_it()
        self.assertTrue(out["signature_ok"])
        self.assertEqual(out["download"]["status"], "FAILED")

    def test_tampered_receipt_is_not_downloaded(self):
        self.fs.tamper_result = True
        out = self.run_it()
        self.assertFalse(out["signature_ok"])
        self.assertIsNone(out["download"])
        self.assertEqual([r for r in self.fs.requests if r[1].startswith("/artifacts/")], [])

    def test_unsigned_answers_are_reported_not_trusted(self):
        self.fs.result = lambda: {"status": "REFUSED", "flags": ["GATED: needs a token"]}
        out = self.run_it()
        self.assertIsNone(out["signature_ok"])
        self.assertIsNone(out["download"])

    def test_errors(self):
        with self.assertRaises(advisor.ServiceError) as ctx:
            self.run_it(key="wrong")
        self.assertIn("wrong API key", str(ctx.exception))
        with self.assertRaises(advisor.ServiceError):
            advisor.submit_and_wait("http://127.0.0.1:9", API_KEY, "m", 10.0, "gguf", sleep=lambda s: None)
        with self.assertRaises(advisor.ServiceError) as ctx:
            advisor.submit_and_wait(self.fs.url, API_KEY, "m", 10.0, "gguf", timeout=0)
        self.assertIn("timed out", str(ctx.exception))


class Ctx:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class FakeStreamlit:
    """Just enough of Streamlit to run app.py: widgets return defaults or scripted answers."""

    def __init__(self, answers=None, submit=True):
        self.answers, self.submit, self.calls, self.session_state = answers or {}, submit, [], {}

    def _log(self, name, args):
        self.calls.append((name, args))

    def texts(self, name):
        return [str(a[0]) for n, a in self.calls if n == name and a]

    def __getattr__(self, name):
        def record(*args, **kw):
            self._log(name, args)
        return record

    def selectbox(self, label, options, index=0, **kw):
        self._log("selectbox", (label,))
        return self.answers.get(label, options[index])

    def radio(self, label, options, index=0, **kw):
        return self.answers.get(label, options[index])

    def number_input(self, label, value=0.0, **kw):
        return self.answers.get(label, value)

    def slider(self, label, *a, value=None, **kw):
        return self.answers.get(label, a[2] if len(a) > 2 else value)

    def text_input(self, label, value="", **kw):
        return self.answers.get(label, value)

    def form_submit_button(self, label, **kw):
        return self.submit

    def button(self, label, **kw):
        return self.answers.get("button:" + label, False)

    def form(self, *a, **kw):
        return Ctx(self)

    def columns(self, spec, **kw):
        return [Ctx(self) for _ in range(spec if isinstance(spec, int) else len(spec))]

    def expander(self, *a, **kw):
        return Ctx(self)

    def empty(self):
        return Ctx(self)


class AppSmoke(unittest.TestCase):
    def run_app(self, answers=None, submit=True):
        fake = FakeStreamlit(answers, submit)
        saved = sys.modules.get("streamlit")
        sys.modules["streamlit"] = fake
        self.addCleanup(lambda: sys.modules.__setitem__("streamlit", saved) if saved else sys.modules.pop("streamlit", None))
        runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
        return fake

    def test_a_default_run_shows_a_fitting_model(self):
        st = self.run_app()
        self.assertTrue(any("fits your machine" in t for t in st.texts("success")))
        self.assertGreaterEqual(len(st.texts("dataframe")) + sum(1 for n, _ in st.calls if n == "dataframe"), 1)
        self.assertIn("Compress it", st.texts("subheader"))

    def test_nothing_is_shown_before_the_form_is_submitted(self):
        st = self.run_app(submit=False)
        self.assertEqual(st.texts("subheader"), [])
        self.assertEqual(st.texts("success"), [])

    def test_a_model_the_machine_cannot_use(self):
        st = self.run_app({"Model": "microsoft/phi-2"})
        self.assertTrue(any("only measured with bitsandbytes" in t for t in st.texts("info")))

    def test_an_unmeasured_model_typed_by_the_user(self):
        st = self.run_app({"...or a Hugging Face model ID": "someone/new-model-1B"})
        self.assertTrue(any("no measurements" in t for t in st.texts("info")))

    def test_other_without_an_id_asks_for_one(self):
        st = self.run_app({"Model": "Other (type a Hugging Face ID)"})
        self.assertTrue(any("Type a Hugging Face model ID" in t for t in st.texts("warning")))
        self.assertEqual(st.texts("subheader"), [])

    def test_custom_budget_and_an_nvidia_card(self):
        st = self.run_app({"Graphics card": "NVIDIA", "Quality you can give up": "Custom", "Custom budget (%)": 3.0})
        families = [a[1] for n, a in st.calls if n == "metric" and a[0] == "Format families"]
        self.assertEqual(families, ["GGUF + bitsandbytes"])
        self.assertIn("3%", [a[1] for n, a in st.calls if n == "metric" and a[0] == "Quality budget"])

    def test_compress_button_runs_the_whole_flow(self):
        fs = FakeService().start()
        self.addCleanup(fs.stop)
        start, tmp = os.getcwd(), tempfile.mkdtemp()
        os.chdir(tmp)
        self.addCleanup(lambda: (os.chdir(start), shutil.rmtree(tmp, ignore_errors=True)))
        st = self.run_app({"Service URL (a running Quantize-as-a-Tool service)": fs.url, "API key": API_KEY,
                           "button:Compress with the service": True})
        self.assertTrue(any("Signature verified" in t for t in st.texts("success")), st.calls[-6:])
        self.assertTrue(any("Downloaded and checked" in t for t in st.texts("success")))
        self.assertTrue(os.path.isdir(os.path.join(tmp, "downloads", "org_model_8.0")))

    def test_compress_without_a_service_asks_for_one(self):
        st = self.run_app({"button:Compress with the service": True})
        self.assertTrue(any("service URL" in t for t in st.texts("warning")))


if __name__ == "__main__":
    unittest.main()
