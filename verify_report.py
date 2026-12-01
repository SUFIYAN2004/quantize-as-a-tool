import base64
import hashlib
import json
import os
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def verify_report(report, trusted_public_key_b64):
    """True only if the report is unmodified AND signed by the trusted key.

    Fails closed: anything malformed (not a dict, odd signature block, bad base64,
    wrong key length) returns False instead of raising.
    """
    try:
        sig = report.get("signature")
        if not isinstance(sig, dict) or sig.get("public_key") != trusted_public_key_b64:
            return False
        body = {k: v for k, v in report.items() if k != "signature"}
        msg = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        Ed25519PublicKey.from_public_bytes(base64.b64decode(trusted_public_key_b64)).verify(
            base64.b64decode(sig["value"]), msg)
        return True
    except Exception:
        return False


WEIGHT_SUFFIXES = (".safetensors", ".gguf")


def folder_sha256(path):
    """SHA-256 over the weight files (*.safetensors and *.gguf, sorted by name), exactly as the
    service computes it.

    Note: only the weights are covered. config.json and the tokenizer files are not (a GGUF
    file carries its tokenizer and metadata inside the file, so those are covered)."""
    h = hashlib.sha256()
    for name in sorted(os.listdir(path)):
        if name.endswith(WEIGHT_SUFFIXES):
            with open(os.path.join(path, name), "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
    return h.hexdigest()


def verify_artifact_folder(folder, receipt, trusted_public_key_b64):
    """True only if the receipt is validly signed by the trusted key AND the weights in
    `folder` hash to the receipt's artifact_sha256. Never raises."""
    try:
        if not verify_report(receipt, trusted_public_key_b64):
            return False
        expected = receipt.get("artifact_sha256")
        if not isinstance(expected, str) or not any(
                n.endswith(WEIGHT_SUFFIXES) for n in os.listdir(folder)):
            return False
        return folder_sha256(folder) == expected
    except Exception:
        return False
