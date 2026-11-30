"""mpirun on a root-login static-ssh head must be allowed to run as root.

Two DigitalOcean MI325X droplets (static-ssh, ssh_user root — DO's GPU images
have no other user) ran a 2-node rccl-tests job on 2026-11-24. mpirun exited 1
before a rank started: "mpirun has detected an attempt to run as root". Neither
mpirun builder passed --allow-run-as-root, so no multi-node job could run on a
root-login box at all. The flag must appear only for a root head, so a non-root
fabric keeps OpenMPI's guard.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from reconciler.adapter import LibvirtAdapter, mpirun_argv, static_ssh_mpirun_kwargs
from reconciler.launcher import OpenMPILauncherAdapter
from reconciler.models import JobSpec, NodeRecord
from reconciler.placement import LaunchPlan, RankPlacement


def node(name: str, ip: str, user: str | None) -> NodeRecord:
    return NodeRecord(node_id=name, name=name, index=-1, ip=ip, provider="static-ssh",
                      gpu=True, ssh_user=user, ssh_key="~/.ssh/gtl_do_mi300x")


def spec() -> JobSpec:
    return JobSpec(name="rccl-2n", image="docker://x@sha256:" + "a" * 64, command=["true"],
                   launcher="mpi", node_count=2, gpu=True)


class TestStaticSshMpirunKwargs:
    @pytest.mark.parametrize("user, allowed", [
        ("root", True),
        ("ubuntu", False),
        ("cluster", False),
        ("rootless", False),   # a prefix of "root" is not root
    ])
    def test_allows_root_only_for_a_root_login(self, user, allowed):
        assert static_ssh_mpirun_kwargs(node("h", "10.0.0.2", user))["allow_run_as_root"] is allowed

    def test_unset_user_falls_back_to_the_fabric_user_which_is_not_root(self):
        assert static_ssh_mpirun_kwargs(node("h", "10.0.0.2", None))["allow_run_as_root"] is False

    def test_rsh_agent_logs_in_as_the_heads_user_with_its_own_key(self):
        kw = static_ssh_mpirun_kwargs(node("h", "10.0.0.2", "root"))
        assert kw["rsh_agent"].startswith("ssh -i ~/.ssh/gtl_do_mi300x ")
        assert kw["rsh_agent"].endswith("-l root")
        assert kw["no_tree_spawn"] is True


class TestMpirunArgv:
    def test_adds_the_flag_when_allowed(self):
        argv = mpirun_argv(2, "hf", "10.0.0.0/24", "10.0.0.2/32", ["true"], allow_run_as_root=True)
        assert "--allow-run-as-root" in argv
        assert argv[-1] == "true"   # per-rank argv stays last

    def test_omits_the_flag_by_default(self):
        assert "--allow-run-as-root" not in mpirun_argv(2, "hf", "a", "b", ["true"])


class TestUnplannedLaunchOnARootHead:
    """The production path that failed: _run_launch with no launch plan."""

    def _launch(self, monkeypatch, user):
        adapter = LibvirtAdapter(log=lambda msg: None)
        sent: list[str] = []
        monkeypatch.setattr("reconciler.adapter.run_logged",
                            lambda argv, *a, **kw: sent.append(argv[-1]) or 0)
        monkeypatch.setattr(adapter, "_scp_to", lambda *a, **kw: None)
        monkeypatch.setattr(adapter, "_ensure_remote_sif", lambda *a, **kw: "/c/x.sif")
        monkeypatch.setattr(adapter, "_node_iface", lambda n: "eth1")
        nodes = [node("val-1", "10.100.0.2", user), node("val-2", "10.100.0.3", user)]
        adapter._run_launch(nodes, "job-1", spec(), "/tmp/cluster/job-1")
        return next(c for c in sent if "mpirun" in c)

    def test_root_head_passes_allow_run_as_root(self, monkeypatch):
        assert "--allow-run-as-root" in self._launch(monkeypatch, "root")

    def test_non_root_head_keeps_openmpis_guard(self, monkeypatch):
        assert "--allow-run-as-root" not in self._launch(monkeypatch, "ubuntu")


class TestPlannedLaunchCompile:
    def _plan(self) -> LaunchPlan:
        ranks = tuple(RankPlacement(global_rank=i, local_rank=0, node=f"val-{i + 1}",
                                    cpu_ids=(), cpu_slots=(), numa_nodes=(), gpu_uuids=(),
                                    gpu_pci_bus_ids=(), visible_gpu_indices=(0,))
                      for i in range(2))
        return LaunchPlan(plan_id="lp", launcher={"type": "openmpi"}, ranks=ranks,
                          validation={}, digests={})

    def _argv(self, **kw):
        return OpenMPILauncherAdapter().compile(
            self._plan(), spec(), node_ips={"val-1": "10.100.0.2", "val-2": "10.100.0.3"},
            workdir="/w", image="/c/x.sif", container_argv=lambda *a, **k: ["true"], **kw).argv

    def test_compile_adds_the_flag_when_allowed(self):
        assert "--allow-run-as-root" in self._argv(allow_run_as_root=True)

    def test_compile_omits_the_flag_by_default(self):
        assert "--allow-run-as-root" not in self._argv()

    def test_run_planned_hands_a_root_heads_permission_to_compile(self, monkeypatch):
        adapter = LibvirtAdapter(log=lambda msg: None)
        seen: list[dict] = []

        class FakeLauncher:
            def unsupported(self, plan, intent):
                return []

            def compile(self, plan, spec_, **kw):
                seen.append(kw)
                from reconciler.launcher import LauncherRendering
                return LauncherRendering(launcher="openmpi", version="", argv=["true"], files={},
                                         per_rank_env={r.global_rank: {} for r in plan.ranks})

        monkeypatch.setattr("reconciler.launcher.for_plan", lambda *a, **kw: FakeLauncher())
        monkeypatch.setattr("reconciler.receipt.build_receipt",
                            lambda *a, **kw: MagicMock(to_dict=lambda: {}))
        monkeypatch.setattr(adapter, "_scp_to", lambda *a, **kw: None)
        monkeypatch.setattr(adapter, "_stage_launch_artifacts", lambda *a, **kw: None)
        monkeypatch.setattr(adapter, "_node_iface", lambda n: "eth1")
        monkeypatch.setattr("reconciler.adapter.run_logged", lambda *a, **kw: 0)
        monkeypatch.setattr("reconciler.adapter.subprocess.run",
                            lambda *a, **kw: MagicMock(returncode=0, stdout=""))
        nodes = [node("val-1", "10.100.0.2", "root"), node("val-2", "10.100.0.3", "root")]
        adapter._run_planned(nodes, "job-1", spec(), "/tmp/cluster/job-1", "/c/x.sif",
                             self._plan().to_dict())
        assert seen and seen[0]["allow_run_as_root"] is True
