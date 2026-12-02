"""Server side of artifact download: the signed artifact_id and GET /artifacts/{id}."""
import asyncio
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock

import tests  # noqa: F401
import quantize_service as qs
from verify_report import verify_report

SAFE = {"model_id": "org/model", "params_millions": 500.0, "flags": [], "safe_to_proceed": True}


def make_folder(root, name="org_model_8.0", files=None):
    folder = os.path.join(root, name)
    os.makedirs(folder, exist_ok=True)
    for fname, data in (files or {"model.safetensors": b"weights" * 100,
                                  "config.json": b"{}", "tokenizer.json": b"{}"}).items():
        with open(os.path.join(folder, fname), "wb") as f:
            f.write(data)
    return folder


class ArtifactIdInReceipt(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.calls = []
        for target, value in (("ARTIFACT_ROOT", self.root),
                              ("fetch_model_report", lambda model_id: dict(SAFE))):
            patcher = mock.patch.object(qs, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_with(self, result):
        def fake_quantize(model_id, budget, bits, out_dir):
            self.calls.append(out_dir)
            return dict(result, artifact_dir=out_dir if result.get("winner") else None)
        with mock.patch.object(qs, "quantize_smart", fake_quantize):
            return qs.quantize_endpoint(qs.Req(model_id="org/model", accuracy_budget_pct=8.0))

    def test_success_carries_a_signed_artifact_id(self):
        out = self.run_with({"status": "SUCCESS", "model_id": "org/model", "winner": "int8",
                             "attempts": [], "artifact_sha256": "ab" * 32})
        self.assertEqual(out["artifact_id"], "org_model_8.0")
        self.assertEqual([os.path.normpath(c) for c in self.calls],
                         [os.path.normpath(os.path.join(self.root, "org_model_8.0"))])
        self.assertTrue(verify_report(out, qs._PUB_B64))
        out["artifact_id"] = "other_model_8.0"          # the id is inside the signature
        self.assertFalse(verify_report(out, qs._PUB_B64))

    def test_no_winner_means_no_artifact_id(self):
        out = self.run_with({"status": "NO_CONFIG_MET_BUDGET", "model_id": "org/model",
                             "winner": None, "attempts": []})
        self.assertNotIn("artifact_id", out)


class DownloadEndpoint(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        patcher = mock.patch.object(qs, "ARTIFACT_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_returns_an_uncompressed_zip_of_the_folder(self):
        files = {"model.safetensors": os.urandom(50_000), "config.json": b'{"a": 1}',
                 "tokenizer.json": b"{}"}
        make_folder(self.root, files=files)
        resp = qs.download_artifact("org_model_8.0")
        self.assertEqual(resp.filename, "org_model_8.0.zip")
        self.assertEqual(resp.media_type, "application/zip")
        with zipfile.ZipFile(resp.path) as z:
            self.assertEqual(sorted(z.namelist()), sorted(files))
            for info in z.infolist():
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(z.read(info), files[info.filename])
        asyncio.run(resp.background())                  # the temporary zip is cleaned up
        self.assertFalse(os.path.exists(resp.path))

    def test_invalid_ids_are_not_found(self):
        make_folder(self.root)
        bad = ["../org_model_8.0", "..", ".", "a/b", "a\\b", "", ".hidden", "a b", "x" * 300,
               "%2e%2e", "org_model_8.0/..", "/etc"]
        for artifact_id in bad:
            resp = qs.download_artifact(artifact_id)
            self.assertEqual(resp.status_code, 404, repr(artifact_id))

    def test_unknown_id_and_plain_files_are_not_found(self):
        with open(os.path.join(self.root, "plainfile"), "w") as f:
            f.write("x")
        self.assertEqual(qs.download_artifact("nothing_here").status_code, 404)
        self.assertEqual(qs.download_artifact("plainfile").status_code, 404)

    def test_symlink_out_of_the_root_is_not_followed(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, True)
        with open(os.path.join(outside, "secret.txt"), "w") as f:
            f.write("secret")
        try:
            os.symlink(outside, os.path.join(self.root, "escape"))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        self.assertEqual(qs.download_artifact("escape").status_code, 404)

    def test_only_regular_files_are_included(self):
        folder = make_folder(self.root, files={"a.txt": b"a"})
        os.makedirs(os.path.join(folder, "subdir"))
        with open(os.path.join(folder, "subdir", "deep.txt"), "w") as f:
            f.write("deep")
        try:
            os.symlink("/etc/hostname", os.path.join(folder, "link.txt"))
        except (OSError, NotImplementedError):
            pass
        resp = qs.download_artifact("org_model_8.0")
        with zipfile.ZipFile(resp.path) as z:
            self.assertEqual(z.namelist(), ["a.txt"])
        asyncio.run(resp.background())


if __name__ == "__main__":
    unittest.main()
