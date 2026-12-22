"""STATUS private (HoE 22 Dec): the repository is public, so `private: true` must keep every byte the server read
prints out of the log, encrypt it to the project's sheet-export key, and round-trip with scripts/decrypt_sheet_export.sh.
Run here through a stand-in ssh that prints a marker and a throwaway key pair in place of the project's."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
WF = ROOT / ".github" / "workflows" / "status.yml"
SECRET = "BOOK-FIGURES-MUST-NOT-PRINT"

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")


def _wf():
    return yaml.safe_load(WF.read_text())


def _step(name):
    return next(s for s in _wf()["jobs"]["status"]["steps"] if s.get("name") == name)


def _env(tmp_path, private, bin_):
    return {"PATH": f"{bin_}:/usr/bin:/bin", "USER_AT": "u", "HOST": "h", "HOME": str(tmp_path), "KINDS": "",
            "PRIVATE": private, "RUNNER_TEMP": str(tmp_path / "rt")}


def _server(tmp_path, code=0):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "ssh").write_text(f'#!/bin/bash\necho "{SECRET}"\necho err-{SECRET} >&2\nexit {code}\n')
    (bin_ / "ssh").chmod(0o755)
    (tmp_path / "rt").mkdir()
    return bin_


def test_public_mode_prints_as_before(tmp_path):
    bin_ = _server(tmp_path)
    res = subprocess.run(["bash", "-e", "-c", _step("Read the server")["run"]], capture_output=True, text=True,
                         check=False, env=_env(tmp_path, "false", bin_))
    assert res.returncode == 0 and SECRET in res.stdout


def test_private_mode_prints_nothing_and_round_trips(tmp_path):
    bin_ = _server(tmp_path)
    env = _env(tmp_path, "true", bin_)
    read = subprocess.run(["bash", "-e", "-c", _step("Read the server")["run"]], capture_output=True, text=True,
                          check=False, env=env)
    assert read.returncode == 0
    assert SECRET not in read.stdout + read.stderr
    # a throwaway key pair stands in for deploy/keys/sheet-export.pub.pem
    work = tmp_path / "work"
    (work / "deploy" / "keys").mkdir(parents=True)
    priv = tmp_path / "priv.pem"
    subprocess.run(["openssl", "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(priv)],
                   check=True, capture_output=True)
    subprocess.run(["openssl", "pkey", "-in", str(priv), "-pubout", "-out",
                    str(work / "deploy" / "keys" / "sheet-export.pub.pem")], check=True, capture_output=True)
    enc = subprocess.run(["bash", "-e", "-c", _step("Encrypt")["run"]], capture_output=True, text=True, check=False,
                         env=env, cwd=work)
    assert enc.returncode == 0, enc.stderr
    assert SECRET not in enc.stdout + enc.stderr
    out = tmp_path / "rt" / "out"
    assert sorted(p.name for p in out.iterdir()) == ["key.bin.enc", "sheet.tar.gz.enc"]
    assert not (tmp_path / "rt" / "plain").exists()
    for p in out.iterdir():
        assert SECRET.encode() not in p.read_bytes()
    dst = tmp_path / "dst"
    subprocess.run(["bash", str(ROOT / "scripts" / "decrypt_sheet_export.sh"), str(out), str(priv), str(dst)],
                   check=True, capture_output=True)
    text = (dst / "status.txt").read_text()
    assert SECRET in text and f"err-{SECRET}" in text


def test_a_failed_read_still_prints_nothing_and_keeps_the_output_for_encrypting(tmp_path):
    bin_ = _server(tmp_path, code=255)
    res = subprocess.run(["bash", "-e", "-c", _step("Read the server")["run"]], capture_output=True, text=True,
                         check=False, env=_env(tmp_path, "true", bin_))
    assert res.returncode == 255
    assert SECRET not in res.stdout + res.stderr
    assert SECRET in (tmp_path / "rt" / "plain" / "status.txt").read_text()


def test_encrypt_fails_without_output(tmp_path):
    bin_ = _server(tmp_path)
    res = subprocess.run(["bash", "-e", "-c", _step("Encrypt")["run"]], capture_output=True, text=True, check=False,
                         env=_env(tmp_path, "true", bin_), cwd=tmp_path)
    assert res.returncode != 0


def test_private_steps_only_run_when_asked_and_default_is_private():
    wf = _wf()
    inp = wf[True]["workflow_dispatch"]["inputs"]["private"]
    assert inp["type"] == "boolean" and inp["default"] is True
    steps = wf["jobs"]["status"]["steps"]
    gated = [s for s in steps if s.get("name") == "Encrypt" or "checkout" in s.get("uses", "")
             or "upload-artifact" in s.get("uses", "")]
    assert len(gated) == 3 and all(s["if"] == "always() && inputs.private" for s in gated)
    up = next(s for s in steps if "upload-artifact" in s.get("uses", ""))
    assert up["with"]["retention-days"] == 3
    assert wf["jobs"]["status"]["permissions"] == {"contents": "read"}
