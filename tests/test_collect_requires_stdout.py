"""A remote collect that did not bring stdout.log back must never pass for a result.

Seen live 2026-11-25: one transient "No route to host" made the drop-zone scp
exit 255 inside LibvirtAdapter.collect (check=False), the job was promoted, and
its drop-zone was empty. StaticSshAdapter inherits this collect.
"""
from __future__ import annotations

import os

import pytest

import reconciler.adapter as ad
from reconciler.models import JobSpec, NodeRecord


def _node():
    return NodeRecord(node_id="n1", name="n1", index=1, ip="10.0.0.1", state="busy")


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(ad, "COLLECT_RETRY_SECONDS", 0.0, raising=False)
    monkeypatch.setattr(ad, "COLLECT_ATTEMPTS", 3, raising=False)


def _fake_copy(monkeypatch, dest, deliver_on):
    """run_logged stand-in: the rm succeeds; scp attempt k (1-based) lands
    stdout.log only when k == deliver_on, and otherwise exits 255."""
    calls = {"scp": 0}

    def run_logged(argv, job_id, **kw):
        if argv[0] != "scp":
            return 0
        calls["scp"] += 1
        if calls["scp"] == deliver_on:
            with open(os.path.join(dest, "stdout.log"), "w") as fh:
                fh.write("ok\n")
            return 0
        return 255

    monkeypatch.setattr(ad, "run_logged", run_logged)
    return calls


def test_a_transient_copy_failure_is_retried(tmp_path, monkeypatch, no_wait):
    dest = str(tmp_path / "drop")
    calls = _fake_copy(monkeypatch, dest, deliver_on=2)
    out = ad.LibvirtAdapter(log=lambda m: None).collect(
        [_node()], "job-x", JobSpec(name="s", image="docker://x"), dest)
    assert out == dest and calls["scp"] == 2
    assert (tmp_path / "drop" / "stdout.log").read_text() == "ok\n"


def test_a_copy_that_never_lands_stdout_fails_the_collect(tmp_path, monkeypatch, no_wait):
    dest = str(tmp_path / "drop")
    calls = _fake_copy(monkeypatch, dest, deliver_on=0)
    with pytest.raises(RuntimeError, match="stdout.log never arrived .* after 3 attempts .*exit 255"):
        ad.LibvirtAdapter(log=lambda m: None).collect(
            [_node()], "job-x", JobSpec(name="s", image="docker://x"), dest)
    assert calls["scp"] == 3


def test_a_zero_exit_without_stdout_is_still_refused(tmp_path, monkeypatch, no_wait):
    """scp exiting 0 is not the criterion; the artifact being there is."""
    dest = str(tmp_path / "drop")

    def run_logged(argv, job_id, **kw):
        return 0

    monkeypatch.setattr(ad, "run_logged", run_logged)
    with pytest.raises(RuntimeError, match="stdout.log never arrived"):
        ad.LibvirtAdapter(log=lambda m: None).collect(
            [_node()], "job-x", JobSpec(name="s", image="docker://x"), dest)


def test_the_first_successful_copy_returns_without_retrying(tmp_path, monkeypatch, no_wait):
    dest = str(tmp_path / "drop")
    calls = _fake_copy(monkeypatch, dest, deliver_on=1)
    ad.LibvirtAdapter(log=lambda m: None).collect(
        [_node()], "job-x", JobSpec(name="s", image="docker://x"), dest)
    assert calls["scp"] == 1
