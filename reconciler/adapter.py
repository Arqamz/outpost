"""ProviderAdapter — how the cluster gets a node AND runs a container on it.

There is deliberately no separate "executor" abstraction: running a container
is just what an adapter does once it owns a node. Which adapter is used is
decided by the node itself — a `local` node (the control-plane host,
GPU-capable) uses LocalHostAdapter (apptainer --nv, run in-process); any other
node uses LibvirtAdapter (ssh + apptainer into the VM); a backend slot uses
its cluster's adapter (KubernetesAdapter, SlinkyAdapter). NullAdapter is the
dry-run no-op. Another backend just implements the same five methods.
"""
from __future__ import annotations
import dataclasses
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from . import inputs as inputs_mod
from .models import (APPTAINER_GPU_FLAG, NodeRecord, JobSpec, RunResult,
                     normalize_gpu_vendor)
from .store import now_iso
from .topology import PROBE_PATH

# Runs ONCE PER RANK inside a k8s pod (KubernetesAdapter, opt-in via
# spec.params.verify_gpu_memory) — see the script for why it must run inside
# the container rather than being read off the pod spec.
GPU_MEMORY_PROBE_PATH = Path(__file__).resolve().parent / "probes" / "gpu-memory-probe.sh"
_GPU_MEMORY_MARKER = "===GPU_MEMORY_PROBE==="


def _log_stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def _is_staging_artifact(name: str) -> bool:
    """Staging files that MUST NOT be collected into the drop-zone: the per-node
    container image (a ~5 GB SIF staged into the workdir), the MPI hostfile, and
    (for a planned launch: mpi run) the compiled launcher appfile/rankfile/
    per-rank scripts. collect() ships the whole workdir, so pulling the image
    back duplicated it once per job and filled /home to 100% (2026-07-21) —
    corrupting the state file mid-write. The image is content-addressed +
    cached (.var/sif-cache) and fully regenerable; only stdout.log, the
    output_dir files, and the three launch-*.yaml artifacts are real results."""
    return (name.endswith(".sif") or name == "hostfile" or
           name.startswith("launcher-"))


REPO_ROOT = os.environ.get("CLUSTER_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBVIRT_DIR = os.path.join(REPO_ROOT, "infra", "libvirt")
ANSIBLE_DIR = os.path.join(REPO_ROOT, "infra", "ansible")
RUNS_DIR = os.path.join(REPO_ROOT, ".var", "runs")   # per-job host workdirs
# Remote drop-zone copy (LibvirtAdapter.collect): attempts, and the base of a
# linear backoff between them, for a transient ssh failure on the copy.
COLLECT_ATTEMPTS = int(os.environ.get("CLUSTER_COLLECT_ATTEMPTS", "4"))
COLLECT_RETRY_SECONDS = float(os.environ.get("CLUSTER_COLLECT_RETRY_SECONDS", "10"))
LOGS_DIR = os.path.join(REPO_ROOT, ".var", "logs")   # replay transcripts (gitignored)
SIF_CACHE_DIR = os.path.join(REPO_ROOT, ".var", "sif-cache")  # docker://→SIF, keyed by digest

# Remote-side counterpart of SIF_CACHE_DIR — a shared, digest-keyed SIF cache
# ON EACH REMOTE NODE, reused across every job that node ever runs (not
# per-job like remote_workdir). Deliberately NOT under /tmp/cluster/<job_id>:
# that dir is wholly owned by one job and wiped/globbed by collect()'s
# `rm -f {remote_workdir}/*.sif` teardown, which must never touch this cache.
# A plain path (no dedicated big disk assumed): safe on any node. A node with
# extra fast local storage (e.g. an AWS instance-store NVMe) can transparently
# redirect it with one symlink at setup time (`ln -sfn /mnt/<bigdisk>/outpost-sif-cache
# /tmp/outpost-sif-cache`) — the code never needs to know or care.
REMOTE_SIF_CACHE_DIR = os.environ.get("CLUSTER_REMOTE_SIF_CACHE_DIR", "/tmp/outpost-sif-cache")
# Safety margin for the remote-pull headroom check, on top of the 2-3x
# multiplier already applied to the known SIF size (see _ensure_remote_sif).
REMOTE_PULL_HEADROOM_MARGIN_BYTES = 2 * 1024 ** 3

# Free space a node must report before we let IT pull and convert the image
# itself, rather than building locally and scp-ing. An absolute floor, not a
# multiple of the image size: knowing the size means pulling the image, which
# is exactly the work this decision exists to avoid (see _ensure_remote_sif).
# 60 GB covers apptainer's OCI blob cache + the unpacked rootfs + the final SIF
# for the largest image outpost runs today (the 13 GB gtl_qwen2_5_sft SIF came
# from ~18 GB of rootfs) with room to spare. Tune per-fleet if a node type is
# routinely tighter than this.
REMOTE_PULL_FLOOR_BYTES = int(os.environ.get(
    "CLUSTER_REMOTE_PULL_FLOOR_BYTES", str(60 * 1024 ** 3)))

# Nodes hold no registry credentials. For a private ECR image the control plane
# mints a token with this AWS profile and hands it to the node only for the
# pull, over stdin. ECR tokens last 12 h; a cached one is reused for 11.
ECR_PROFILE = os.environ.get("CLUSTER_ECR_PROFILE", "")
ECR_TOKEN_TTL_S = 11 * 3600
_ECR_HOST_RE = re.compile(r"^\d{12}\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com$")
_ecr_tokens: dict[str, tuple[float, str]] = {}


# Where job inputs (reconciler/inputs.py) are cached, keyed by manifest digest.
LOCAL_INPUTS_DIR = os.environ.get("CLUSTER_INPUTS_DIR", os.path.join(REPO_ROOT, ".var", "inputs"))
REMOTE_INPUTS_DIR = os.environ.get("CLUSTER_REMOTE_INPUTS_DIR", "/tmp/outpost-inputs")


def _staged(spec: JobSpec, root: str, run_sh, log) -> JobSpec:
    if not spec.inputs:
        return spec
    return dataclasses.replace(spec, mounts=inputs_mod.stage(spec.inputs, root, run_sh, log))


def _local_sh(job_id: str):
    return lambda script, stdin: run_logged(["sh", "-c", script], job_id, check=False,
                                            input=stdin)


def registry_host(image: str) -> str:
    ref = image.split("://", 1)[-1]
    head, slash, _ = ref.partition("/")
    return head if slash and ("." in head or ":" in head or head == "localhost") else ""


def registry_login(image: str) -> tuple[str, str] | None:
    """(user, password) for pulling `image`, or None when its registry needs none."""
    host = registry_host(image)
    m = _ECR_HOST_RE.match(host)
    if not m:
        return None
    if not ECR_PROFILE:
        raise RuntimeError(
            f"{image} is in a private ECR registry ({host}) and outpost has no credentials "
            "for it — set CLUSTER_ECR_PROFILE to an AWS profile that can pull from it")
    cached = _ecr_tokens.get(host)
    if cached and time.monotonic() - cached[0] < ECR_TOKEN_TTL_S:
        return "AWS", cached[1]
    out = subprocess.run(["aws", "--profile", ECR_PROFILE, "--region", m.group(1),
                          "ecr", "get-login-password"], capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(
            f"could not mint an ECR token for {host} with profile {ECR_PROFILE!r}: "
            f"{out.stderr.strip()[-300:]} — refresh that profile's credentials "
            "(e.g. `aws sso login`)")
    _ecr_tokens[host] = (time.monotonic(), out.stdout.strip())
    return "AWS", _ecr_tokens[host][1]

# SSH params for reaching VMs (match infra/libvirt/config.env defaults).
SSH_USER = os.environ.get("CLUSTER_SSH_USER", "cluster")
SSH_KEY = os.environ.get("CLUSTER_SSH_PRIVKEY", os.path.expanduser("~/.ssh/outpost-cluster-ssh"))

# Keepalives are LOAD-BEARING, not hygiene. A job phase runs the benchmark
# through a single foreground ssh, and a benchmark is silent for minutes at a
# time (STREAM prints nothing while "Optimizing..."). A silent TCP connection
# across a NAT — every cloud node reached over a public address — gets reaped by
# an idle timer with no FIN, and ssh with no keepalive then blocks FOREVER on a
# socket that will never speak again.
#
# That is not one lost job: the reconciler drives every node from one loop, so a
# single hung ssh starves the whole cluster. Observed live 2026-09-14 — an L40S
# STREAM run finished on the node (results in stdout.log, zero apptainer procs)
# while the reconciler sat in that ssh for 25 minutes and nine jobs queued for a
# completely idle H100 behind it.
#
# With these set, a dead connection dies after roughly
# SSH_ALIVE_INTERVAL * SSH_ALIVE_COUNT seconds and the phase fails loudly, which
# the job state machine already knows how to handle. Generous by default: the
# point is to bound the wait, not to police a slow link.
SSH_ALIVE_INTERVAL = int(os.environ.get("CLUSTER_SSH_ALIVE_INTERVAL", "30"))
SSH_ALIVE_COUNT = int(os.environ.get("CLUSTER_SSH_ALIVE_COUNT", "10"))
SSH_CONNECT_TIMEOUT = int(os.environ.get("CLUSTER_SSH_CONNECT_TIMEOUT", "30"))


def ssh_keepalive_opts() -> list[str]:
    """ssh -o flags that bound how long a dead connection can hang."""
    return ["-o", f"ServerAliveInterval={SSH_ALIVE_INTERVAL}",
            "-o", f"ServerAliveCountMax={SSH_ALIVE_COUNT}",
            "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT}"]

# ── Kubernetes backend params ────────────────────────────────────────────────
# Two GPU modes, selected by CLUSTER_K8S_GPU_MODE (or a job's own
# spec.params["gpu_mode"], which wins per-job):
#   "shared" (default — today's exact behaviour, byte-for-byte unchanged): one
#     physical GPU sliced across N ranks. KAI schedules the gang (explicit
#     PodGroup) and HAMi-core hard-caps each rank's VRAM via the `gpu-memory`
#     annotation. Stood up out of band by infra/k8s/setup.sh (KinD dev box).
#   "dedicated": a real multi-node cluster where every rank gets its own whole
#     GPU via a plain `nvidia.com/gpu` resource request — no VRAM slicing, no
#     gang scheduler, no KAI/HAMi at all. Stood up out of band by
#     infra/k8s/setup-kubeadm.sh (real kubeadm cluster, nvidia-device-plugin).
# All env-overridable so a differently-installed cluster (other queue, other
# CRD version) needs no code change. "shared" defaults verified live against
# the `outpost` kind cluster 2026-07-30.
K8S_GPU_MODE = os.environ.get("CLUSTER_K8S_GPU_MODE", "shared")           # shared | dedicated
K8S_NAMESPACE_PREFIX = os.environ.get("CLUSTER_K8S_NS_PREFIX", "outpost-")
K8S_PODGROUP_APIVERSION = os.environ.get("CLUSTER_K8S_PODGROUP_APIVERSION",
                                         "scheduling.run.ai/v2alpha2")
K8S_QUEUE = os.environ.get("CLUSTER_K8S_QUEUE", "default-queue")          # KAI queue ("shared" mode)
K8S_GPU_MEMORY_MB = int(os.environ.get("CLUSTER_K8S_GPU_MEMORY_MB", "2048"))  # HAMi cap/rank ("shared" mode)
K8S_SCHEDULER = os.environ.get("CLUSTER_K8S_SCHEDULER", "kai-scheduler")  # ("shared" mode)
K8S_GPU_COUNT = int(os.environ.get("CLUSTER_K8S_GPU_COUNT", "1"))         # nvidia.com/gpu per rank ("dedicated" mode)
K8S_DEVICE_PLUGIN_NAMESPACE = os.environ.get("CLUSTER_K8S_DEVICE_PLUGIN_NS",
                                             "nvidia-device-plugin")      # ("dedicated" mode)
K8S_CONTEXT = os.environ.get("CLUSTER_K8S_CONTEXT", "")                   # kubectl --context
K8S_RUN_TIMEOUT_S = float(os.environ.get("CLUSTER_K8S_RUN_TIMEOUT", "1800"))
K8S_POLL_INTERVAL_S = float(os.environ.get("CLUSTER_K8S_POLL_INTERVAL", "5"))
# Distributed rendezvous: every gang gets a headless Service so ranks resolve
# each other by DNS, and rank 0's stable name is injected as MASTER_ADDR — the
# env torchrun / c10d / NCCL-over-TCP expect. Named "gang" so a pod's FQDN is
# rank-<i>.gang.<ns>.svc.cluster.local (pod hostname=rank-<i>, subdomain=gang).
K8S_RDZV_SERVICE = "gang"
K8S_MASTER_PORT = os.environ.get("CLUSTER_K8S_MASTER_PORT", "29500")
# N ranks share ONE physical GPU, so intra-device P2P is the known-broken NCCL
# transport here — disable it by default (a real multi-GPU box would not). A
# job's own env wins (it's merged after), so this is only a sane default.
K8S_DEFAULT_ENV = {"NCCL_P2P_DISABLE": "1"}
# Container-waiting reasons that will never resolve on their own — fail the gang
# fast instead of waiting out the whole run timeout on e.g. a bad image ref.
K8S_FATAL_WAIT_REASONS = {"ImagePullBackOff", "ErrImagePull", "InvalidImageName",
                          "CreateContainerConfigError", "CreateContainerError"}

# ── Slinky (Slurm on Kubernetes) backend params ─────────────────────────────
# Outpost reaches a Slinky cluster only through `kubectl exec` into one of its
# login pods (sbatch/squeue/sacct/scancel). It needs no network path to
# slurmctld or slurmrestd. Job workdirs live on a filesystem that the login pod
# and every slurmd pod mount at the same path. Defaults match the tashkil
# platform's install (namespace `slurm`, LoginSet `main`, /scratch).
SLINKY_NAMESPACE = os.environ.get("CLUSTER_SLINKY_NAMESPACE", "slurm")
SLINKY_LOGIN_SELECTOR = os.environ.get("CLUSTER_SLINKY_LOGIN_SELECTOR",
                                       "app.kubernetes.io/name=login")
SLINKY_LOGIN_CONTAINER = os.environ.get("CLUSTER_SLINKY_LOGIN_CONTAINER", "login")
SLINKY_WORKDIR_ROOT = os.environ.get("CLUSTER_SLINKY_WORKDIR_ROOT", "/scratch/outpost")
# Where enroot unpacks layers while building a squashfs. It needs a filesystem
# that takes overlay whiteouts AND can back an overlay mount. Tashkil Slinky
# clusters created since 2026-10-19 give the login pod a disk-backed volume and
# point ENROOT_TEMP_PATH at it, so by default ("") outpost uses the pod's own.
# An older login pod has no such dir (seen on FSx, 2026-10-14): Lustre fails
# the overlay mount, the container's own overlay root refuses whiteout device
# nodes, and /tmp is a RAM tmpfs too small for an NGC image. There, set
# CLUSTER_SLINKY_ENROOT_TEMP_IMAGE to a path on the shared filesystem: a sparse
# ext4 image there is loop-mounted at CLUSTER_SLINKY_ENROOT_TEMP in the
# (privileged) login pod.
SLINKY_ENROOT_TEMP_IMAGE = os.environ.get("CLUSTER_SLINKY_ENROOT_TEMP_IMAGE", "")
SLINKY_ENROOT_TEMP = os.environ.get(
    "CLUSTER_SLINKY_ENROOT_TEMP", "/var/tmp/outpost-enroot" if SLINKY_ENROOT_TEMP_IMAGE else "")
SLINKY_ENROOT_TEMP_SIZE = os.environ.get("CLUSTER_SLINKY_ENROOT_TEMP_SIZE", "64G")
SLINKY_PARTITION = os.environ.get("CLUSTER_SLINKY_PARTITION", "")   # "" = the cluster's default
SLINKY_MPI = os.environ.get("CLUSTER_SLINKY_MPI", "pmix")           # srun --mpi for launcher: mpi
SLINKY_RUN_TIMEOUT_S = float(os.environ.get("CLUSTER_SLINKY_RUN_TIMEOUT", "3600"))
SLINKY_POLL_INTERVAL_S = float(os.environ.get("CLUSTER_SLINKY_POLL_INTERVAL", "10"))
SLINKY_KEEP_WORKDIR = os.environ.get("CLUSTER_SLINKY_KEEP_WORKDIR", "0") == "1"
# How long slurmctld may be unreachable before a phase gives up. The controller
# can restart (seen 2026-10-14: its node went NotReady under a job's memory
# pressure) while slurmd keeps running the job.
SLINKY_CTLD_GRACE_S = float(os.environ.get("CLUSTER_SLINKY_CTLD_GRACE", "600"))
SLINKY_TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                          "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
# kubectl-side failures that say nothing about the command being run, so a
# safe-to-repeat call is retried (CLUSTER_SLINKY_TRANSPORT_RETRIES attempts).
KUBECTL_TRANSPORT_ERRORS = ("unexpected EOF", "lost connection", "connection refused", "was refused",
                            "connection reset by peer", "Unable to connect to the server",
                            "i/o timeout", "TLS handshake timeout", "error dialing backend",
                            "http2: client connection lost", "use of closed network connection")
SLINKY_TRANSPORT_RETRIES = int(os.environ.get("CLUSTER_SLINKY_TRANSPORT_RETRIES", "6"))
SLINKY_TRANSPORT_BACKOFF_S = float(os.environ.get("CLUSTER_SLINKY_TRANSPORT_BACKOFF", "5"))
# enroot's nvidia hook injects the driver only when the container environment
# names the GPUs; NGC images set these, plain images do not. Slurm's own GRES
# binding still decides which GPU the task gets.
SLINKY_RANK_SH = ('export RANK="$SLURM_PROCID" LOCAL_RANK="$SLURM_LOCALID" '
                  'LOCAL_WORLD_SIZE="${SLURM_NTASKS_PER_NODE:-1}"; exec "$@"')
SLINKY_GPU_ENV = {"NVIDIA_VISIBLE_DEVICES": "all",
                  "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"}
# Pending reasons that will never clear by waiting.
SLINKY_FATAL_PENDING_REASONS = {"BadConstraints", "PartitionConfig", "PartitionNodeLimit",
                                "InvalidAccount", "InvalidQOS", "JobHeldAdmin", "JobHeldUser",
                                "ReqNodeNotAvail, UnavailableNodes", "PartitionDown",
                                "PartitionInactive"}


def job_log_path(job_id: str) -> str:
    return os.path.join(LOGS_DIR, f"{job_id}.log")


def append_job_log(job_id: str, text: str) -> None:
    """Append a line to a job's full replay transcript (.var/logs/<job_id>.log):
    every phase transition AND every command's live output, chronological, in
    one file — the point is a single place to review or replay exactly what
    happened to one job, independent of whatever else was on screen at the time."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    if not text.endswith("\n"):
        text += "\n"
    with open(job_log_path(job_id), "a") as f:
        f.write(text)


def run_logged(argv: list[str], job_id: str, cwd: str | None = None, check: bool = True,
               env: dict | None = None, input: str | None = None) -> int:
    """Run a subprocess, streaming combined stdout+stderr live to THIS process's
    stdout (so a `reconcile` tick is still watchable in real time) while also
    appending every line to the job's replay log. Returns the exit code; raises
    CalledProcessError on failure unless check=False (matches subprocess.run).
    env=None inherits this process's environment (subprocess.Popen's own
    default); pass a dict to override/extend it. `input` goes to stdin and is
    never logged, which is how a credential reaches a remote command."""
    header = f"$ {' '.join(shlex.quote(a) for a in argv)}"
    print(header)
    append_job_log(job_id, f"{now_iso()} {header}")
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            stdin=subprocess.PIPE if input is not None else None)
    if input is not None:
        proc.stdin.write(input)
        proc.stdin.close()
    lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
    proc.wait()
    if lines:
        append_job_log(job_id, "".join(lines))
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, argv)
    return proc.returncode


def node_ssh_id(node: NodeRecord) -> tuple[str, str]:
    """(ssh_user, ssh_key) for reaching a node — its own credentials if set (a
    static/EC2 node uses `ubuntu` + its keypair), else the cluster-wide default."""
    return node.ssh_user or SSH_USER, node.ssh_key or SSH_KEY


def node_gpu_binds(node: NodeRecord) -> list[str]:
    """`apptainer --nv` driver binds to use when running a GPU job ON THIS node.
    node.gpu_binds (comma-sep) if set — the REMOTE node's own driver paths, which
    must exist there (a NixOS worker: /nix/store,/run/opengl-driver; an Ubuntu
    worker: empty, --nv self-detects). Falls back to the control plane's global
    CLUSTER_GPU_BINDS only for a LOCAL node (same filesystem as the control
    plane), so a remote worker never inherits the control plane's host paths."""
    if node.gpu_binds:
        return [b for b in node.gpu_binds.split(",") if b]
    if node.local:
        return [b for b in os.environ.get("CLUSTER_GPU_BINDS", "").split(",") if b]
    return []


def ssh_base(ip: str, user: str | None = None, key: str | None = None) -> list[str]:
    """argv prefix for reaching a cluster node over ssh. Module-level (not a
    LibvirtAdapter detail) because the hybrid MPI path on the host stages images
    into VMs with the exact same fabric. user/key default to the cluster fabric's;
    a static node passes its own (see node_ssh_id)."""
    return ["ssh", "-i", key or SSH_KEY, "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", *ssh_keepalive_opts(),
            f"{user or SSH_USER}@{ip}"]


def scp_to(ip: str, src: str, dst: str, job_id: str,
           user: str | None = None, key: str | None = None) -> None:
    # scp inherits the same hazard: a 5 GB SIF transfer across a NAT is exactly
    # the long, quiet connection an idle timer kills.
    argv = ["scp", "-i", key or SSH_KEY, "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", *ssh_keepalive_opts(),
            src, f"{user or SSH_USER}@{ip}:{dst}"]
    run_logged(argv, job_id)


def _with_preflight_probe(files: dict[str, str], probe_script: str,
                          remote_workdir: str) -> dict[str, str]:
    """Prepend the placement-probe.sh TEXT (inlined, same way GTL's own
    probe.wrap_command splices its probe before a benchmark) to every rank
    script's `exec` line, so each rank writes its own observation before
    becoming the workload — the probe runs under the exact rankfile/appfile/
    env the workload will, which is the whole point of a PREFLIGHT check. This
    only holds for env because launcher.py's compile() `export`s every
    per-rank var into the script BEFORE this preamble is spliced in — the
    probe itself never starts a container, so a var only reaching the
    container via `--env` (never the host shell) would otherwise read back
    unset here, and falsely report a mismatch for a correctly-applied binding.

    `set -- "{remote_workdir}"` gives the probe its $1 explicitly: the script
    itself defaults $1 to `/out`, which is right INSIDE the container (where
    output_dir is bind-mounted) but this runs BEFORE `exec` swaps the rank
    into the container — found live against real VMs, where the unset default
    silently wrote (or failed to write) under a bare, unrelated `/out` on the
    VM's own filesystem instead of the workdir collect() actually ships."""
    out = {}
    for name, content in files.items():
        if name.startswith("launcher-rank-") and "\nexec " in content:
            preamble = f'(set -- {shlex.quote(remote_workdir)}; {probe_script}) >/dev/null 2>&1\n'
            content = content.replace("\nexec ", "\n" + preamble + "exec ", 1)
        out[name] = content
    return out


def _sif_cache_name(ref: str, sif: dict | None = None) -> str:
    """A stable per-image SIF filename — a prebuilt SIF's own file digest, else
    the image's content digest when the ref is digest-pinned (the norm), else a
    hash of the ref string."""
    if sif:
        return f"sha256-{sif['sha256'].removeprefix('sha256:')}.sif"
    m = re.search(r"@sha256:([0-9a-f]{64})", ref)
    key = f"sha256-{m.group(1)}" if m else hashlib.sha256(ref.encode()).hexdigest()[:16]
    return f"{key}.sif"


def _sif_fetch_script(image: str, sif: dict | None, tmp: str, final: str,
                      login: tuple[str, str] | None) -> str:
    """Shell that lands `image` as a SIF at `final` unless it is already there:
    a prebuilt SIF is downloaded and refused unless its sha256 is the pinned one;
    otherwise the OCI image is converted. A registry password is read from stdin."""
    q = shlex.quote
    if login:
        creds = (f'read -r APPTAINER_DOCKER_PASSWORD; '
                 f'export APPTAINER_DOCKER_USERNAME={q(login[0])} APPTAINER_DOCKER_PASSWORD; ')
    else:
        creds = ""
    if sif:
        want = sif["sha256"].removeprefix("sha256:")
        refusal = (f"{sif['ref']} is not the pinned SIF sha256:{want} — "
                   "republish the SIF or fix the image pin")
        fetch = (f"apptainer pull --force {q(tmp)} {q(sif['ref'])} && "
                 f"{{ echo {q(want + '  ' + tmp)} | sha256sum -c --quiet - || "
                 f"{{ echo {q(refusal)} >&2; rm -f {q(tmp)}; exit 1; }}; }}")
    else:
        fetch = f"apptainer build --force {q(tmp)} {q(image)}"
    return f"test -f {q(final)} || {{ {creds}{fetch} && mv {q(tmp)} {q(final)}; }}"


def ensure_local_sif(image: str, job_id: str, sif: dict | None = None) -> str:
    """Resolve a job image to a LOCAL .sif path for MPI staging.

    Single-node runs hand `image` straight to `apptainer exec`, which consumes a
    `docker://…@digest` ref directly. MPI staging can't: it scp's the image file
    onto every rank's node, so a registry ref must be materialized into a real
    SIF on the host first. A path that's already a local file passes through.

    The SIF is built ONCE per image digest into a shared cache and reused across
    jobs — a `--runs 3` batch (three jobs) or repeated suites all share one
    build. Building per-job instead duplicated a ~5G SIF per job AND ran the
    concurrent ~26G rootfs unpacks that filled the disk. The flock serializes a
    cold-cache stampede (the batch's first jobs racing to build the same SIF):
    the winner builds, the rest block then reuse."""
    if os.path.isfile(image):
        return image
    if "://" not in image and not image.startswith(("docker-daemon:", "oci:", "sif:")):
        raise RuntimeError(
            f"job image {image!r} is neither a local file nor a pullable ref "
            "(expected a .sif path or docker://…@sha256:…)")
    os.makedirs(SIF_CACHE_DIR, exist_ok=True)
    cached = os.path.join(SIF_CACHE_DIR, _sif_cache_name(image, sif))
    with open(cached + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.isfile(cached):
            tmp = f"{cached}.{job_id}.tmp"   # build to tmp, atomic-rename in on success
            # Unset, apptainer's rootfs-unpack tmpdir defaults to $TMPDIR/tmp,
            # which on this host is a 31G tmpfs (RAM-backed) shared with
            # everything else — fine for a small image, but a 16G+ image's
            # rootfs unpack exceeded its free space outright ("no space left
            # on device" mid-unpack, confirmed live on the 3B LoRA image).
            # Point both the OCI blob cache and the unpack tmpdir at
            # SIF_CACHE_DIR instead — real disk, not memory, and where the
            # remote static-ssh build path already points its own equivalents
            # (see the APPTAINER_CACHEDIR/APPTAINER_TMPDIR env line below).
            build_env = dict(os.environ)
            build_env["APPTAINER_CACHEDIR"] = os.path.join(SIF_CACHE_DIR, ".apptainer-cache")
            build_env["APPTAINER_TMPDIR"] = os.path.join(SIF_CACHE_DIR, ".apptainer-tmp")
            os.makedirs(build_env["APPTAINER_CACHEDIR"], exist_ok=True)
            os.makedirs(build_env["APPTAINER_TMPDIR"], exist_ok=True)
            login = registry_login(sif["ref"] if sif else image)
            run_logged(["sh", "-c", _sif_fetch_script(image, sif, tmp, cached, login)],
                       job_id, env=build_env, input=f"{login[1]}\n" if login else None)
    return cached


def gpu_launch_extras() -> tuple[list[str], dict]:
    """Extra --bind paths for GPU (apptainer --nv), read from the env the nix dev
    shell exports DECLARATIVELY (CLUSTER_GPU_BINDS). Nothing is detected at runtime
    here — the shell owns the host specifics, so a non-NixOS host just exports a
    different value. Unset -> nothing extra; --nv's own driver detection suffices.

    Deliberately NOT forcing CLUSTER_GPU_LD_LIBRARY_PATH as a container --env: verified
    live that overriding it shadows a full-OS image's own glibc ahead of its ld.so
    search path (nvidia/cuda:*-ubuntu* segfaulted/missing-lib'd on nvidia-smi with
    it set, ran clean without it) — --nv already wires the driver's own userspace
    libs correctly for a normal OCI image. Only a from-scratch/minimal container
    with no libc of its own would need it; that's not a case this cluster runs
    today, so there's nothing to wire it through for."""
    binds = [b for b in os.environ.get("CLUSTER_GPU_BINDS", "").split(",") if b]
    return binds, {}


def node_gpu_vendor(node: NodeRecord) -> str:
    """The node's GPU stack, "nvidia" for any record written before the field
    existed (or carrying an empty value)."""
    return normalize_gpu_vendor(getattr(node, "gpu_vendor", "") or "nvidia")


def job_gpu_vendor(nodes: list[NodeRecord], spec: JobSpec) -> str:
    """The one GPU vendor a GPU job's container launch is built for.

    Only GPU nodes count (a CPU node's vendor field is meaningless), and a job
    whose GPU nodes disagree is refused: one argv carries one flag, and an
    NVIDIA rank given --rocm (or the reverse) gets no GPU at all."""
    if not spec.gpu:
        return "nvidia"
    vendors = {node_gpu_vendor(n) for n in nodes if n.gpu} or {"nvidia"}
    if len(vendors) > 1:
        raise RuntimeError(
            f"job spans GPU nodes of different vendors ({', '.join(sorted(vendors))}: "
            f"{', '.join(f'{n.name}={node_gpu_vendor(n)}' for n in nodes if n.gpu)}); "
            "one launch cannot drive both — pin nodes of one vendor (params.node_name)")
    return vendors.pop()


def require_nvidia(nodes: list[NodeRecord], backend: str) -> None:
    """Refuse an AMD GPU node on a backend that only knows the NVIDIA path.

    Every backend but static-ssh launches GPU work the NVIDIA way (`--nv`,
    `nvidia.com/gpu`, pyxis/enroot's NVIDIA hook). Handed an AMD node it would
    not fail — it would start the container with no GPU wired in, and the job
    would either fall back to CPU or crash somewhere far from the cause. This
    makes it fail HERE, naming the cause."""
    amd = [n.name for n in nodes if n.gpu and node_gpu_vendor(n) == "amd"]
    if amd:
        raise RuntimeError(
            f"{backend} backend cannot run AMD GPU node(s) {', '.join(amd)}: it only "
            "implements the NVIDIA GPU path. Register the box as a static-ssh node "
            "(cluster add-node, gpu_vendor: amd) — see docs/05-gpu-and-apptainer.md")


def _vendor_kw(vendor: str) -> dict:
    """container_argv kwargs for `vendor`. Empty for NVIDIA so every NVIDIA call
    is exactly the call it was before vendors existed (and a caller-supplied
    container_argv with the old signature keeps working)."""
    return {} if vendor == "nvidia" else {"gpu_vendor": vendor}


def container_argv(spec: JobSpec, bind_src: str, bind_dst: str,
                   extra_binds: list[str] | None = None,
                   extra_env: dict | None = None,
                   gpu_vendor: str = "nvidia") -> list[str]:
    """Build the argv that runs `spec.image` with its command, binding a host
    dir to the job's output_dir. Pure function — the single place that knows how
    apptainer/docker are invoked. `image` may be a SIF path or a docker[://] ref
    (apptainer runs both). extra_binds/extra_env layer on GPU driver paths.

    gpu_vendor picks the GPU flag for a gpu job: "nvidia" -> `--nv`, "amd" ->
    `--rocm` (apptainer binds /dev/kfd + /dev/dri and the host's ROCm libs)."""
    extra_binds = extra_binds or []
    env = {**spec.env, **(extra_env or {})}
    gpu_vendor = normalize_gpu_vendor(gpu_vendor)
    if spec.runtime == "docker":
        if spec.gpu and gpu_vendor != "nvidia":
            raise RuntimeError(
                f"runtime docker has no {gpu_vendor} GPU path here (only --gpus all, "
                "which is NVIDIA's); run AMD GPU jobs with runtime: apptainer (--rocm)")
        argv = ["docker", "run", "--rm"]
        if spec.gpu:
            argv += ["--gpus", "all"]
        argv += ["-v", f"{bind_src}:{bind_dst}"]
        for b in extra_binds:
            argv += ["-v", f"{b}:{b}"]
        for m in spec.mounts:
            argv += ["-v", m]
        for k, v in env.items():
            argv += ["-e", f"{k}={v}"]
        return argv + [spec.image] + list(spec.command)
    # default: apptainer
    argv = ["apptainer", "exec"]
    if spec.gpu:
        # bind the host's GPU driver/devices into the container: --nv (NVIDIA)
        # or --rocm (AMD: /dev/kfd, /dev/dri, host ROCm libs)
        argv += [APPTAINER_GPU_FLAG[gpu_vendor]]
    argv += ["--bind", f"{bind_src}:{bind_dst}"]
    for b in [*extra_binds, *spec.mounts]:
        argv += ["--bind", b]
    for k, v in env.items():
        argv += ["--env", f"{k}={v}"]
    return argv + [spec.image] + list(spec.command)


def fabric_if_include(nodes: list[NodeRecord]) -> tuple[str, str]:
    """Return `(btl_if_include, oob_if_include)` — the MCA values pinning
    OpenMPI's two TCP planes to the cluster0 fabric. They DIFFER, and both forms
    are hard-won hybrid-launch lessons (mpirun runs on the host, whose cluster0
    address is a bridge, virbr-cluster, sharing the box with a zoo of other
    virtual interfaces: docker0, br-*, veth*, tailscale0, virbr0, plus the real
    wifi/LAN nic):

    - OOB (orted control channel) -> a list of each node's EXACT `/32`, e.g.
      `192.168.71.1/32,192.168.71.11/32`. Given the `/24` subnet, OpenMPI 4.1.x's
      OOB matcher mis-resolves among the interface zoo and rejects the bridge
      outright ("None of the TCP networks ... could be found"); an exact /32
      binds cleanly.
    - BTL (rank<->rank data) -> the `/24` subnet. The inverse bug: OpenMPI 4.1.x's
      BTL `/32` matching is broken — it "matches" EVERY interface and ends up
      advertising the host's wifi/docker addresses (192.168.18.x, 172.x) that a
      VM can't reach, so the first MPI collective hangs forever. The `/24` matches
      only the two real cluster addresses (host .1, VM .1x).

    Both are GLOBAL to the mpirun and forwarded to every orted, so both must be
    valid on every node: each node matches its own /32 in the OOB list (and
    ignores the rest — OpenMPI tolerates non-matching list entries), and every
    node's cluster address is inside one of the BTL /24s.

    The BTL value is EVERY node's /24, deduplicated, not just rank 0's. It used
    to be rank 0's alone, which silently assumed one flat /24 — true of the
    libvirt fabric this was written for (192.168.71.0/24) and false on a cloud
    VPC, where two instances in one subnet group routinely land in different
    /24s. On an AWS pair at 172.31.30.182 and 172.31.29.187 the include was
    `172.31.30.0/24`, which excludes rank 1 outright: orted starts, the first
    collective finds no usable route, and the job dies with the generic
    "lack of common network interfaces" wall of text that names everything
    except the cause. A one-subnet cluster is unaffected — the set collapses to
    the single entry it produced before.

    Still /24s rather than one widened prefix: the docstring above is why. A
    /32 BTL list is broken in OpenMPI 4.1.x (it matches every interface), and
    widening to a /16 would re-admit exactly the unreachable host interfaces
    the /24 exists to exclude.

    Uses `mpi_ip`, not `ip` — this is peer-facing (what one orted advertises
    to the others), not the orchestrator's SSH target (see NodeRecord.mpi_ip)."""
    oob = ",".join(f"{n.mpi_ip}/32" for n in nodes)
    subnets: list[str] = []
    for n in nodes:
        net = ".".join(n.mpi_ip.split(".")[:3]) + ".0/24"
        if net not in subnets:
            subnets.append(net)
    return ",".join(subnets), oob


def static_ssh_mpirun_kwargs(head: "NodeRecord") -> dict:
    """How mpirun on a static-ssh HEAD reaches its siblings, and whether it may
    run as root.

    A static-ssh box never gets the libvirt fabric's key, so mpirun needs the
    node's own credential (the SAME key named in node.ssh_key, staged at
    ~/.ssh/<basename> ON the head) to reach its siblings over their mpi_ip, with
    tree spawn off so every launch originates from the head.

    Cloud GPU images log in as root (DigitalOcean droplets have no other user),
    and OpenMPI refuses to start as root unless told it may: every multi-node
    job on such a box exited 1 with "mpirun has detected an attempt to run as
    root" before a rank started (two MI325X droplets, 2026-11-24). The flag is
    passed only when the head's login user IS root, so a non-root fabric keeps
    OpenMPI's guard."""
    user = head.ssh_user or SSH_USER
    agent = (f"ssh -i ~/.ssh/{os.path.basename(head.ssh_key or 'id_rsa')} "
             f"-o IdentitiesOnly=yes -o StrictHostKeyChecking=no "
             f"-o UserKnownHostsFile=/dev/null -l {user}")
    return {"rsh_agent": agent, "no_tree_spawn": True,
            "allow_run_as_root": user == "root"}


def mpirun_argv(np: int, hostfile: str, btl_if_include: str, oob_if_include: str,
                per_rank_argv: list[str], rsh_agent: str | None = None,
                no_tree_spawn: bool = False, env_vars: dict[str, str] | None = None,
                allow_run_as_root: bool = False) -> list[str]:
    """Wrap a per-rank container argv (from container_argv) in mpirun, one rank
    per claimed node (--map-by node) over the cluster's own TCP fabric — the MCA
    if_include options (see fabric_if_include) keep mpirun off any other interface.

    rsh_agent: how mpirun reaches remote nodes. On a head VM the default plain
    `ssh` works (the fabric key + ~/.ssh/config are staged on every VM by the
    bootstrap role); when mpirun runs on the HOST (hybrid jobs) it must be told
    to use the cluster key + user explicitly. no_tree_spawn forces every remote
    launch to originate from the head — OpenMPI's default tree spawn would make
    one VM launch its sibling re-using the same agent string, whose key path
    only exists on the host.

    env_vars: exported via `-x` to every rank. btl/oob_if_include (above) only
    pins the classic TCP BTL/OOB planes — an HPC-X image's UCX/UCC transport has
    its own device-selection mechanism those MCA params never reach (see
    _node_iface); passing UCX_NET_DEVICES/UCX_TLS here is this path's
    counterpart of the per-rank env injection _run_planned's launcher.compile()
    already does.

    allow_run_as_root: see static_ssh_mpirun_kwargs."""
    argv = [
        "mpirun", "-np", str(np), "--hostfile", hostfile, "--map-by", "node",
        "--mca", "btl", "tcp,self",
        "--mca", "btl_tcp_if_include", btl_if_include,
        "--mca", "oob_tcp_if_include", oob_if_include,
    ]
    if rsh_agent:
        argv += ["--mca", "plm_rsh_agent", rsh_agent]
    if no_tree_spawn:
        argv += ["--mca", "plm_rsh_no_tree_spawn", "1"]
    if allow_run_as_root:
        argv.append("--allow-run-as-root")
    for k, v in (env_vars or {}).items():
        argv += ["-x", f"{k}={v}"]
    return argv + per_rank_argv


def write_appfile(path: str, rank_lines: list[tuple[str, list[str]]]) -> None:
    """Write an OpenMPI appfile: one `-np 1 --host <ip> <argv...>` line per rank.
    Unlike a single shared command, an appfile lets each rank run a DIFFERENT
    per-rank argv — which is exactly what a hybrid job needs: rank 0 (the GPU
    host) gets `apptainer exec --nv` plus the NixOS driver binds, while the VM
    ranks get a plain launch (no --nv warning on a GPU-less guest, and none of
    the host-only `/nix/store` / `/run/opengl-driver` binds whose source paths
    don't exist inside a VM — a missing bind source is a hard apptainer error).

    OpenMPI's appfile parser splits each line on whitespace and does NOT honor
    shell quoting, so every token must be whitespace-free. That holds for our
    argv: apptainer paths live under /tmp/cluster/<job_id> and env is passed as
    `--env KEY=VAL` with space-free values."""
    with open(path, "w") as f:
        for ip, argv in rank_lines:
            f.write(f"-np 1 --host {ip} " + " ".join(argv) + "\n")


def mpirun_appfile_argv(appfile: str, btl_if_include: str, oob_if_include: str,
                        rsh_agent: str | None = None,
                        no_tree_spawn: bool = False) -> list[str]:
    """mpirun driving a per-rank appfile instead of one shared command. Global
    options (fabric pinning via if_include — see fabric_if_include, the rsh agent,
    tree-spawn) stay on the command line; the per-rank command AND host placement
    come from the appfile lines, so no separate --hostfile / -np / --map-by is
    passed here. See write_appfile and mpirun_argv for the rest of the rationale."""
    argv = [
        "mpirun",
        "--mca", "btl", "tcp,self",
        "--mca", "btl_tcp_if_include", btl_if_include,
        "--mca", "oob_tcp_if_include", oob_if_include,
    ]
    if rsh_agent:
        argv += ["--mca", "plm_rsh_agent", rsh_agent]
    if no_tree_spawn:
        argv += ["--mca", "plm_rsh_no_tree_spawn", "1"]
    return argv + ["--app", appfile]


class ProviderAdapter(ABC):
    name: str = "abstract"

    # node lifecycle (job_id: whose phase this is, for the replay log — a node
    # can outlive any one job, but each provision/bootstrap/deprovision call
    # happens on behalf of exactly one)
    @abstractmethod
    def provision(self, node: NodeRecord, job_id: str) -> None: ...
    @abstractmethod
    def deprovision(self, node: NodeRecord, job_id: str) -> None: ...
    @abstractmethod
    def bootstrap(self, nodes: list[NodeRecord], job_id: str) -> None: ...

    # workload lifecycle (head node = nodes[0]). `plan`: the resolved LaunchPlan
    # dict from reconciler.py's _phase_plan, or None for a job with no
    # placement request (the pre-existing case) — only LibvirtAdapter's
    # launcher: mpi path acts on it; every other adapter ignores it.
    @abstractmethod
    def run(self, nodes: list[NodeRecord], job_id: str, spec: JobSpec,
           plan: dict | None = None) -> RunResult: ...
    @abstractmethod
    def collect(self, nodes: list[NodeRecord], job_id: str, spec: JobSpec, dest: str) -> str: ...

    # placement (reconciler.py's _phase_plan; only a launcher: mpi job carrying
    # a launch block ever calls this). NOT abstract: an adapter that never sees
    # one (k8s, and most callers today) inherits this default rather than every
    # adapter needing a stub. The default raises rather than fabricating a
    # topology — a wrong affinity silently binds a rank to the far socket.
    def probe_topology(self, node: NodeRecord, job_id: str) -> dict:
        raise NotImplementedError(f"{self.name} adapter cannot probe topology")


class NullAdapter(ProviderAdapter):
    """Logs intents, touches nothing. Default for dry-run / skeleton runs."""
    name = "null"

    def __init__(self, log=_log_stderr):
        self.log = log

    def provision(self, node, job_id):    self.log(f"[null] provision {node.name} (no-op)")
    def deprovision(self, node, job_id):  self.log(f"[null] deprovision {node.name} (no-op)")
    def bootstrap(self, nodes, job_id):   self.log(f"[null] bootstrap {[n.name for n in nodes]} (no-op)")

    def run(self, nodes, job_id, spec, plan=None):
        self.log(f"[null] would run '{spec.image or '(no image)'}' on {nodes[0].name}")
        return RunResult(job_id, nodes[0].name, None, note="dry-run (null adapter)")

    def collect(self, nodes, job_id, spec, dest):
        self.log(f"[null] would collect -> {dest}")
        os.makedirs(dest, exist_ok=True)
        return dest

    def probe_topology(self, node, job_id):
        # A synthetic single-GPU node, deterministic per node name (not
        # random) — lets a launch block resolve and preview end-to-end in
        # dry-run without real hardware, but it's a MADE-UP machine: never
        # runs a real workload, so nothing downstream depends on it being
        # accurate the way a real probe's output must be.
        self.log(f"[null] would probe topology on {node.name} (synthetic 4-core/1-GPU)")
        return {
            "probe_version": "1", "hostname": node.name, "scope": "host",
            "allowed_cpus": "0-3", "online_cpus": "0-3",
            "cpus": [{"id": i, "core": i, "socket": 0, "numa": 0} for i in range(4)],
            "numa": [{"id": 0, "cpulist": "0-3", "memory_mib": 65536}],
            "gpus": [{"index": 0, "uuid": f"GPU-null-{node.name}", "pci_bus_id": "0000:00:00.0",
                     "memory_mib": 16384, "name": "null-adapter synthetic GPU", "numa": 0}],
            "topo_matrix": "\tGPU0\tCPU Affinity\tNUMA Affinity\nGPU0\t X \t0-3\t0\n",
            "launcher": {"type": "openmpi", "version": "0.0.0-null"},
        }


class LocalHostAdapter(ProviderAdapter):
    """The control-plane host as a GPU node. The host already exists, so
    provision/deprovision are no-ops; the container runs in-process with --nv."""
    name = "localhost"

    def __init__(self, log=_log_stderr):
        self.log = log

    def provision(self, node, job_id):
        self.log(f"[localhost] {node.name} already up — no provisioning")

    def deprovision(self, node, job_id):
        self.log(f"[localhost] {node.name} left running (host is not destroyed)")

    def bootstrap(self, nodes, job_id):
        # Just verify the runtimes exist; the host is already configured.
        if shutil.which("apptainer") is None:
            self.log("[localhost] WARNING: apptainer not found on host "
                     "(install it before running real jobs — nix dev shell, or on "
                     "Ubuntu the pinned .deb, see docs/07-ubuntu-setup.md)")
        else:
            self.log("[localhost] apptainer present")
        # mpirun only matters if this host becomes a hybrid job's MPI head.
        mpirun = shutil.which("mpirun")
        if mpirun:
            out = subprocess.run([mpirun, "--version"], capture_output=True, text=True).stdout
            self.log(f"[localhost] mpirun present ({out.splitlines()[0].strip() if out else 'version unknown'})")
        else:
            self.log("[localhost] WARNING: mpirun not found on host — hybrid MPI jobs "
                     "will fail (on Ubuntu: apt install openmpi-bin, matching the VMs' 4.1.x)")

    def run(self, nodes, job_id, spec, plan=None):
        # `plan` is ignored here: this adapter's launcher: mpi path is the
        # HYBRID one (host GPU + VMs, one appfile), a different shape from
        # the plain multi-VM case LibvirtAdapter's planned path targets.
        require_nvidia(nodes, "local-host")
        node = nodes[0]
        workdir = os.path.join(RUNS_DIR, job_id)
        os.makedirs(workdir, exist_ok=True)
        if spec.is_dry_run:
            return RunResult(job_id, node.name, None, workdir, note="no image -> dry-run")
        spec = _staged(spec, LOCAL_INPUTS_DIR, _local_sh(job_id), self.log)
        if spec.launcher == "mpi" and len(nodes) > 1:
            return self._run_mpi(nodes, job_id, spec)
        if plan is not None:
            return self._run_local_planned(node, job_id, spec, workdir, plan)
        # GPU jobs get the driver bind/env the nix shell exported declaratively.
        extra_binds, extra_env = gpu_launch_extras() if spec.gpu else ([], {})
        # Same digest-keyed SIF cache the hybrid MPI path already uses
        # (ensure_local_sif) — without this, a plain single-node job re-pulled
        # AND re-converted spec.image's docker:// ref from scratch via
        # apptainer's own ephemeral build on EVERY run, even repeat runs of
        # the identical image on this same host. The conversion only needs to
        # happen once per digest, not once per job.
        run_spec = spec
        if spec.runtime != "docker" and "://" in spec.image:
            run_spec = dataclasses.replace(spec, image=ensure_local_sif(spec.image, job_id, spec.image_sif))
        argv = container_argv(run_spec, workdir, spec.output_dir, extra_binds, extra_env)
        stdout_path = os.path.join(workdir, "stdout.log")
        header = f"$ {' '.join(shlex.quote(a) for a in argv)}"
        self.log(f"[localhost] {header}")
        append_job_log(job_id, f"{now_iso()} {header}")
        with open(stdout_path, "w") as out:
            rc = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT).returncode
        # workdir/stdout.log is the job's egress artifact (collect() ships it to
        # the drop-zone); mirror it into the replay log too for a one-stop view.
        with open(stdout_path) as f:
            append_job_log(job_id, f.read())
        return RunResult(job_id, node.name, rc, workdir, stdout_path, f"apptainer exit={rc}")

    def _run_local_planned(self, node: NodeRecord, job_id: str, spec: JobSpec,
                           workdir: str, plan: dict) -> RunResult:
        """The launcher.for_plan() path, executed in-process on this host — the
        single-node counterpart of LibvirtAdapter._run_planned. A launcher:
        single intent always resolves to exactly one rank
        (LocalProcessLauncherAdapter refuses more), so there is no
        rankfile/appfile/multi-node staging to do: rendering.files land
        directly under workdir and rendering.argv runs as a direct child
        process — no ssh/scp, this adapter already runs everything locally."""
        from . import launcher as launcher_mod
        from .placement import LaunchPlan
        from .receipt import PLACEMENT_PROBE_PATH, build_receipt
        import yaml

        launch_plan = LaunchPlan.from_dict(plan)
        launcher_adapter = launcher_mod.for_plan(launch_plan, spec.launcher)
        unmet = launcher_adapter.unsupported(launch_plan, spec.launch or {})
        if unmet:
            raise launcher_mod.LauncherUnsupported("; ".join(unmet))
        rendering = launcher_adapter.compile(launch_plan, spec, node_ips={node.name: node.ip},
                                             workdir=workdir, image=spec.image)

        require_preflight = bool(((spec.launch or {}).get("validation") or {})
                                 .get("require_preflight"))
        files = rendering.files
        if require_preflight:
            files = _with_preflight_probe(files, PLACEMENT_PROBE_PATH.read_text(), workdir)
        for name, content in files.items():
            with open(os.path.join(workdir, name), "w") as f:
                f.write(content)

        inner = " ".join(shlex.quote(a) for a in rendering.argv)
        stdout_path = os.path.join(workdir, "stdout.log")
        header = f"$ {inner}"
        self.log(f"[localhost] (planned, {len(launch_plan.ranks)} rank(s)) {header}")
        append_job_log(job_id, f"{now_iso()} {header}")
        with open(stdout_path, "w") as out:
            rc = subprocess.run(rendering.argv, stdout=out, stderr=subprocess.STDOUT).returncode
        with open(stdout_path) as f:
            append_job_log(job_id, f.read())

        observations: list[dict] = []
        preflight_dir = os.path.join(workdir, "preflight")
        if require_preflight and os.path.isdir(preflight_dir):
            for name in os.listdir(preflight_dir):
                try:
                    with open(os.path.join(preflight_dir, name)) as f:
                        observations.append(json.load(f))
                except (OSError, json.JSONDecodeError):
                    continue
        # This adapter has no --report-bindings equivalent of its own
        # (LocalProcessLauncherAdapter's own CAPABILITIES already say so) —
        # binding_report stays None, exactly like the mpi-planned path does
        # for a launcher that made no binding claim.
        receipt = build_receipt(launch_plan, observations, binding_report=None,
                                preflight_ran=require_preflight)
        artifacts = {"launch-intent.yaml": spec.launch, "launch-plan.yaml": plan,
                    "launch-receipt.yaml": receipt.to_dict()}
        for name, doc in artifacts.items():
            with open(os.path.join(workdir, name), "w") as f:
                yaml.safe_dump(doc, f, sort_keys=False)

        return RunResult(job_id, node.name, rc, workdir, stdout_path,
                         note=f"local planned exit={rc}")

    def _run_mpi(self, nodes: list[NodeRecord], job_id: str, spec: JobSpec) -> RunResult:
        """Hybrid multi-node launch: mpirun runs ON THE HOST (nodes[0], the GPU
        node) and spans it plus the job's VM nodes in one launch. The host's
        appfile entry is its cluster0 bridge address — a local interface, so
        mpirun forks rank 0 in place and only the VM ranks go over ssh (no sshd
        needed on the host). VM ranks talk TCP back to the host on the bridge.
        The workdir is the SAME absolute path on every node (the image + bind
        source must exist everywhere), and the VM `cluster` user can't mkdir
        under the operator's $HOME — /tmp is the one place both sides can. (If
        mpirun ever fails to detect the bridge address as local, swap the host's
        appfile `--host` value for `localhost` — the btl/oob if_include MCA
        params, not the host string, decide which endpoints rank 0 advertises.)

        Unlike the VM-headed path (LibvirtAdapter._run_launch, one shared per-rank
        command), this uses a per-rank APPFILE so the ranks can differ: rank 0
        (the GPU host) gets `--nv` + the NixOS driver binds the dev shell
        exported, while the VM ranks get a plain launch. A shared command can't
        express that — --nv's driver binds don't exist on the guests, and a
        missing bind source is a hard apptainer error. See write_appfile."""
        head = nodes[0]
        if shutil.which("mpirun") is None:
            raise RuntimeError(
                "mpirun not found on host — hybrid MPI needs the host's OpenMPI to "
                "match the VMs' 4.1.x (nix dev shell pins it via flake.nix; on "
                "Ubuntu: apt install openmpi-bin)")
        workdir = f"/tmp/cluster/{job_id}"
        os.makedirs(workdir, exist_ok=True)
        # The image must sit at the SAME absolute path on the host and every VM
        # (the appfile references one path for all ranks). Materialize a
        # docker://…@digest ref into a SIF at that shared path; a local .sif is
        # copied there. Either way `image` is workdir/image.sif everywhere.
        image = f"{workdir}/image.sif"
        src = ensure_local_sif(spec.image, job_id, spec.image_sif)
        if os.path.abspath(src) != os.path.abspath(image):
            shutil.copy2(src, image)
        appfile = f"{workdir}/appfile"
        for n in nodes[1:]:
            run_logged(ssh_base(n.ip) + [f"mkdir -p {workdir}"], job_id)
            scp_to(n.ip, image, image, job_id)

        # rank 0 (host): --nv + the declaratively-exported GPU binds (on NixOS,
        # /nix/store + /run/opengl-driver so the driver's userspace resolves).
        rank_spec = dataclasses.replace(spec, image=image)
        gpu_binds, _ = gpu_launch_extras()
        host_argv = container_argv(dataclasses.replace(rank_spec, gpu=True),
                                   workdir, spec.output_dir, extra_binds=gpu_binds)
        # VM ranks: no GPU on the guest -> plain launch (no --nv, no host binds).
        # Their inputs are staged on each VM, under the remote cache root.
        vm_mounts = []
        for n in nodes[1:]:
            vm_mounts = _staged(spec, REMOTE_INPUTS_DIR, lambda s, i, n=n: run_logged(
                ssh_base(n.ip) + [s], job_id, check=False, input=i), self.log).mounts
        vm_argv = container_argv(dataclasses.replace(rank_spec, gpu=False, mounts=vm_mounts),
                                 workdir, spec.output_dir)
        # mpi_ip, not ip — the appfile line is what a PEER rank connects to,
        # not the orchestrator's ssh target (see NodeRecord.mpi_ip).
        rank_lines = [(head.mpi_ip, host_argv)] + [(n.mpi_ip, vm_argv) for n in nodes[1:]]
        write_appfile(appfile, rank_lines)

        btl_inc, oob_inc = fabric_if_include(nodes)
        # OpenMPI whitespace-splits the agent string into argv, so this works as
        # long as SSH_KEY contains no spaces (the default path doesn't).
        agent = (f"ssh -i {SSH_KEY} -o IdentitiesOnly=yes -o StrictHostKeyChecking=no "
                 f"-o UserKnownHostsFile=/dev/null -l {SSH_USER}")
        argv = mpirun_appfile_argv(appfile, btl_inc, oob_inc, rsh_agent=agent, no_tree_spawn=True)
        stdout_path = f"{workdir}/stdout.log"
        header = f"$ {' '.join(shlex.quote(a) for a in argv)}"
        self.log(f"[localhost] (mpirun head, {len(nodes)} ranks, per-rank appfile) {header}")
        append_job_log(job_id, f"{now_iso()} {header}")
        with open(stdout_path, "w") as out:
            rc = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT).returncode
        with open(stdout_path) as f:
            append_job_log(job_id, f.read())
        return RunResult(job_id, head.name, rc, workdir, stdout_path,
                         note=f"hybrid mpirun np={len(nodes)} (appfile) exit={rc}")

    def collect(self, nodes, job_id, spec, dest):
        # Hybrid MPI runs use the shared /tmp workdir (same path as the VM
        # ranks — see _run_mpi); single-node host runs keep the .var/runs scratch.
        if spec.launcher == "mpi" and len(nodes) > 1:
            workdir = f"/tmp/cluster/{job_id}"
        else:
            workdir = os.path.join(RUNS_DIR, job_id)
        os.makedirs(dest, exist_ok=True)
        if os.path.isdir(workdir):
            for name in os.listdir(workdir):
                if _is_staging_artifact(name):
                    continue
                src = os.path.join(workdir, name)
                dst = os.path.join(dest, name)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)
        return dest

    def probe_topology(self, node, job_id):
        proc = subprocess.run(["sh", "-c", PROBE_PATH.read_text()],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"topology probe failed on {node.name}: {proc.stderr.strip()}")
        return json.loads(proc.stdout)


class LibvirtAdapter(ProviderAdapter):
    """VM nodes: virsh define/start for lifecycle, ssh + apptainer for workloads."""
    name = "libvirt"

    # gen-inventory.sh regenerates ONE shared file (infra/ansible/inventory/hosts.ini)
    # from whatever's currently live cluster-wide. With the reconciler now advancing
    # jobs concurrently (see reconciler.tick), two jobs' bootstrap() calls can land
    # in the same instant; without this lock their gen-inventory.sh invocations could
    # interleave writes to that shared file. Only the (fast) regenerate+read window
    # is serialized — the actual ansible-playbook run below is NOT held under it, so
    # concurrent jobs still bootstrap in parallel, just never with a torn inventory.
    _inventory_lock = threading.Lock()

    def __init__(self, log=_log_stderr):
        self.log = log

    def _ssh_base(self, node: NodeRecord) -> list[str]:
        return ssh_base(node.ip, *node_ssh_id(node))

    def provision(self, node, job_id):
        self.log(f"[libvirt] provisioning {node.name}")
        run_logged([os.path.join(LIBVIRT_DIR, "vm-define.sh"), str(node.index)], job_id)

    def deprovision(self, node, job_id):
        self.log(f"[libvirt] deprovisioning {node.name}")
        run_logged([os.path.join(LIBVIRT_DIR, "vm-destroy.sh"), str(node.index)], job_id)

    def bootstrap(self, nodes, job_id):
        # Inventory is regenerated from live libvirt state, then the one role runs
        # scoped to THIS job's nodes only (--limit) — the regenerated inventory
        # lists every currently-running VM cluster-wide (gen-inventory.sh doesn't
        # know about jobs), so without --limit this job's ansible-playbook run
        # would also touch every OTHER job's nodes that happen to be up right now,
        # including ones mid-boot for a concurrently-provisioning job (a real
        # failure seen live: job A's bootstrap failed because job B's freshly
        # -created VMs weren't SSH-ready yet, even though A never touched them).
        #
        # cwd=ANSIBLE_DIR matters too: ansible only auto-discovers ansible.cfg
        # (which sets StrictHostKeyChecking=no / UserKnownHostsFile=/dev/null for
        # the cluster0 fabric) relative to the CURRENT DIRECTORY, not the playbook's
        # path. Without it, connections fall back to ambient SSH defaults and
        # intermittently fail host-key verification with no prompt to answer it.
        self.log(f"[libvirt] bootstrapping {[n.name for n in nodes]}")
        shared = os.path.join(ANSIBLE_DIR, "inventory", "hosts.ini")
        job_inventory = os.path.join(ANSIBLE_DIR, "inventory", f"hosts-{job_id}.ini")
        want = {n.name for n in nodes}
        # gen-inventory.sh rewrites ONE shared hosts.ini listing every running
        # domain cluster-wide, and it only lists domains virsh reports 'running'.
        # Under concurrent jobs that shared file is a race on two axes:
        #   1) a freshly-provisioned VM can miss the 'running' window (domstate
        #      lags the start) -> this job's node is absent from the file;
        #   2) another job's gen-inventory rewrite can be read half-written, so
        #      ansible parses the host line but not the trailing [nodes:vars]
        #      (losing ansible_user=cluster + the key path) and falls back to the
        #      host user -> "Permission denied (publickey)" UNREACHABLE (exit 4).
        # Both silently corrupted runs on 2026-07-21. Fix: under the lock,
        # regenerate until every requested node is present, then snapshot the file
        # to a PER-JOB inventory ansible reads alone — no shared mutable state for
        # a concurrent writer to tear. Fail closed if the nodes never appear.
        deadline = time.monotonic() + 120
        while True:
            with self._inventory_lock:
                run_logged([os.path.join(LIBVIRT_DIR, "gen-inventory.sh")], job_id)
                ready = want <= self._inventory_hosts(shared)
                if ready:
                    shutil.copy2(shared, job_inventory)  # atomic snapshot, still locked
            if ready:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"bootstrap aborted: {sorted(want - self._inventory_hosts(shared))} "
                    f"not in the ansible inventory after 120s (domain not 'running'?) "
                    f"— refusing to run the play on zero hosts and mark it bootstrapped")
            time.sleep(5)
        limit = ",".join(n.name for n in nodes)
        try:
            run_logged(["ansible-playbook", "-i", job_inventory,
                       "--limit", limit, "site.yml"], job_id, cwd=ANSIBLE_DIR)
        finally:
            try:
                os.remove(job_inventory)
            except OSError:
                pass

    @staticmethod
    def _inventory_hosts(inventory: str) -> set[str]:
        """Host names in the generated inventory's [nodes] group (each line is
        `<name> ansible_host=<ip>`; skip comments, blanks, and [section]/vars)."""
        hosts: set[str] = set()
        for line in Path(inventory).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "[")) or "ansible_host=" not in line:
                continue
            hosts.add(line.split()[0])
        return hosts

    def run(self, nodes, job_id, spec, plan=None):
        head = nodes[0]
        remote_workdir = f"/tmp/cluster/{job_id}"
        if spec.is_dry_run:
            return RunResult(job_id, head.name, None, remote_workdir, note="no image -> dry-run")
        # Only a static-ssh box can be an AMD GPU node: a libvirt VM has no GPU
        # passed through, so one claiming to be AMD is a registry mistake that
        # would otherwise run with --rocm and no devices.
        require_nvidia([n for n in nodes if n.provider != "static-ssh"], "libvirt")
        vendor = job_gpu_vendor(nodes, spec)
        for n in nodes:
            staged = _staged(spec, REMOTE_INPUTS_DIR, lambda s, i, n=n: run_logged(
                self._ssh_base(n) + [s], job_id, check=False, input=i), self.log)
        spec = staged
        # A resolved plan always takes the planned path, regardless of node
        # count or launcher: intra-node multi-rank placement (e.g. one_per_rank
        # across every GPU on one 8-GPU box, launcher: mpi) has exactly one
        # node but many ranks, and a single-container launcher: single plan
        # (one node, one rank — HPL's own internal mpirun) is the same shape
        # from here. By the time run() is called, _phase_provision/_phase_plan
        # have already guaranteed a non-None plan only exists for a shape this
        # backend accepts — dropping to the plain unplanned path here would
        # silently discard the resolved placement either way.
        if plan is not None or (spec.launcher == "mpi" and len(nodes) > 1):
            return self._run_launch(nodes, job_id, spec, remote_workdir, plan)
        # A GPU job on a remote node adds the node's OWN driver binds for
        # `apptainer --nv` (node.gpu_binds), whose source paths must exist ON
        # THAT node — a NixOS worker needs /nix/store,/run/opengl-driver; an
        # Ubuntu worker sets none (--nv self-detects). This is the remote
        # counterpart of the host's CLUSTER_GPU_BINDS (LocalHostAdapter), except
        # it's per-node because it's the REMOTE box's filesystem, not ours.
        extra_binds = node_gpu_binds(head) if spec.gpu else []
        # Same digest-keyed SIF cache _run_launch already uses for multi-node
        # jobs (_ensure_remote_sif) — without this, a plain single-node job
        # (launcher: single, the common case) re-pulled AND re-converted
        # spec.image's docker:// ref from scratch via apptainer's own
        # ephemeral build on EVERY run, even repeat runs of the identical
        # image on the identical node. Confirmed live: a large image took on
        # the order of hours to mksquashfs (gzip-only mksquashfs on the
        # worker AMI) — the conversion only needs to happen once per (node,
        # digest), not once per job.
        run_spec = spec
        if spec.runtime != "docker" and "://" in spec.image:
            run_spec = dataclasses.replace(spec, image=self._ensure_remote_sif(head, spec.image, job_id, spec.image_sif))
        argv = container_argv(run_spec, remote_workdir, spec.output_dir, extra_binds=extra_binds,
                              **_vendor_kw(vendor))
        inner = " ".join(shlex.quote(a) for a in argv)
        stdout_log = f"{remote_workdir}/stdout.log"
        # tee into the workdir (not just captured by run_logged's replay log):
        # collect() scp's remote_workdir wholesale, so this is what makes stdout
        # land in the drop-zone per the documented egress contract (stdout.log +
        # output_dir) — the same place a caller already looks for a job's
        # output_dir files, so container stdout (for tools that print results
        # rather than only writing files) shows up there too.
        # PIPESTATUS preserves the container's real exit code through the pipe
        # (the cluster user's shell is bash — see cloud-init/user-data.tpl).
        remote = (f"mkdir -p {remote_workdir} && ({inner}) 2>&1 | tee {stdout_log}; "
                  f"exit ${{PIPESTATUS[0]}}")
        self.log(f"[libvirt] ssh {head.name}: {inner}")
        rc = run_logged(self._ssh_base(head) + [remote], job_id, check=False)
        return RunResult(job_id, head.name, rc, remote_workdir, stdout_log, note=f"remote exit={rc}")

    def _scp_to(self, node: NodeRecord, src: str, dst: str, job_id: str) -> None:
        scp_to(node.ip, src, dst, job_id, *node_ssh_id(node))

    def _node_iface(self, node: NodeRecord) -> str:
        """The network interface actually carrying `node.mpi_ip` on `node` —
        needed to pin UCX's own device selection for cross-node MPI.
        `fabric_if_include` (below) already pins the classic TCP BTL/OOB
        planes by IP/subnet, which OpenMPI's `*_if_include` options accept
        directly; UCX has no such subnet-matching mode — `UCX_NET_DEVICES`
        wants an actual device name.

        Looked up against `mpi_ip`, not `ip` — deliberately: this asks "which
        interface does a PEER rank's traffic land on," and on a NAT'd cloud
        (confirmed on Nebius) `ip` (the orchestrator's SSH target, a public
        address) is never bound to any interface on the guest at all — only
        the private `mpi_ip` is. Reached over SSH via `ip` regardless; the
        grep target inside that session is `mpi_ip`.

        Confirmed LIVE this matters, not just in theory: on a shared box that
        also runs a kubelet/CNI workload (see the summary doc's "Operational
        findings"), UCX auto-selected a pod-network veth and advertised an
        address the peer rank could never reach — `ucp_ep_create(...) failed:
        Destination is unreachable`, segfaulting `MPI_Init` on both ranks
        (`job-1e25ee9612ff`). This never touches the node's own kubelet/CNI
        config — it only tells THIS job's MPI runtime which device to use,
        the same way CUDA_VISIBLE_DEVICES tells it which GPU to use."""
        proc = subprocess.run(
            self._ssh_base(node) +
            [f"ip -o -4 addr show | grep -F {shlex.quote(node.mpi_ip + '/')} | awk '{{print $2}}' | head -1"],
            capture_output=True, text=True)
        iface = proc.stdout.strip()
        if not iface:
            raise RuntimeError(
                f"could not determine {node.name}'s network interface for {node.mpi_ip} "
                f"(mpi_ip{'=cluster_ip' if node.cluster_ip else ', same as ip since cluster_ip is unset'}) "
                "— needed to pin UCX away from any other interface (e.g. a CNI veth) on the box"
            )
        return iface

    def _remote_free_bytes(self, node: NodeRecord) -> int:
        """Free space on WHATEVER filesystem actually backs REMOTE_SIF_CACHE_DIR
        — not `/` unconditionally. A node with a dedicated big/fast disk (e.g.
        an AWS instance-store NVMe) symlinks REMOTE_SIF_CACHE_DIR onto it (see
        the constant's docstring); `df` follows the symlink to the real mount
        on its own, so this reports THAT filesystem's headroom, not root's."""
        target = shlex.quote(REMOTE_SIF_CACHE_DIR)
        proc = subprocess.run(
            self._ssh_base(node) + [f"mkdir -p {target} && df --output=avail -B1 {target} | tail -1"],
            capture_output=True, text=True)
        try:
            return int(proc.stdout.strip())
        except ValueError:
            return 0  # df failed/unparseable -> treat as no headroom, forces the safe scp fallback

    def _ensure_remote_sif(self, node: NodeRecord, image: str, job_id: str,
                           sif: dict | None = None) -> str:
        """Get `image` onto `node`'s own disk as a cached, digest-keyed SIF at
        REMOTE_SIF_CACHE_DIR — shared across every job that node ever runs, not
        just this one. First job to touch a given digest on a given node pays a
        real transfer; every later job on that node wanting the SAME digest (all
        four gtl suites share one pinned image today) is a cache hit — zero
        transfer, zero build. Mirrors ensure_local_sif's shared-cache/flock
        design, remote side.

        For a cold cache, prefers a direct remote `apptainer build --force
        <tmp> docker://…` (the node's own internet egress — confirmed live to
        be fast, unlike the ~0.7-0.9MB/s SSM-tunnelled scp this would otherwise
        go through) over scp-ing a locally-built copy, but ONLY when the node
        reports enough free disk for apptainer's docker:// -> SIF build:
        roughly 2-3x the final image size at once (compressed OCI layers in
        its blob cache + the unpacked rootfs mid-conversion + the final SIF)
        — see _run_launch's docstring for the earlier attempt that hit
        "no space left on device" without this check. Falls back to the
        original scp-from-local-cache path when headroom is insufficient or
        the node's free space can't be read, landing in the shared cache
        instead of a per-job dir either way.

        A prebuilt SIF (`sif`) skips all of that: the node downloads it from the
        registry, which needs no conversion headroom, and keeps it only if its
        sha256 is the pinned one."""
        name = _sif_cache_name(image, sif)
        final = f"{REMOTE_SIF_CACHE_DIR}/{name}"
        lock = f"{REMOTE_SIF_CACHE_DIR}/{name}.lock"
        probe = subprocess.run(self._ssh_base(node) +
                               [f"mkdir -p {REMOTE_SIF_CACHE_DIR} && test -f {final}"])
        if probe.returncode == 0:
            self.log(f"[sif-cache] {node.name}: {name} already cached, reusing (no transfer)")
            return final

        tmp = f"{final}.{job_id}.tmp"
        avail = None if sif else self._remote_free_bytes(node)
        if sif or avail >= REMOTE_PULL_FLOOR_BYTES:
            # NOTE: deliberately NOT calling ensure_local_sif() here. It used to
            # run unconditionally, above this branch, purely so os.path.getsize()
            # could size a headroom check — meaning the control plane pulled and
            # mksquashfs'd the whole image locally and then, on this path, threw
            # it away unused. For the 13 GB gtl_qwen2_5_sft image that was tens
            # of minutes of wasted local work per cold digest, it grew a 37 GB
            # local cache, and it FAILED JOBS: job-924b58eadc6e died with
            # "no space left on device" on the CONTROL PLANE while building a SIF
            # that the remote path would never have touched (2026-09-16).
            #
            # Sizing the check needs the image size, which cannot be known
            # without pulling it — and pulling it is the thing being avoided. So
            # the check becomes an absolute floor instead of a multiple: enough
            # room for apptainer's blob cache + unpacked rootfs + final SIF for
            # any image outpost ships, with margin. Below the floor we fall back
            # to the local build + scp, which is when paying for a local SIF is
            # actually justified.
            if sif:
                self.log(f"[sif-cache] {node.name}: pulling the prebuilt SIF {sif['ref']}")
            else:
                self.log(f"[sif-cache] {node.name}: remote-pulling {image} directly "
                         f"({avail / 1e9:.1f}GB avail >= {REMOTE_PULL_FLOOR_BYTES / 1e9:.1f}GB floor)")
            # apptainer's OWN OCI blob cache + build-time rootfs unpack tmpdir
            # default to $HOME/.apptainer/cache and $TMPDIR/system-/tmp — NOT
            # wherever the final SIF is told to land. Left unredirected, the
            # headroom check above is checking the wrong filesystem for two of
            # the build's three space consumers: confirmed LIVE, a build with
            # 116GB free at REMOTE_SIF_CACHE_DIR still filled a 15GB root disk
            # ("no space left on device" mid-unpack under /tmp) because the
            # blob cache and rootfs tmpdir both silently used root. Pinning
            # both env vars onto REMOTE_SIF_CACHE_DIR's own filesystem is what
            # actually makes the headroom check meaningful.
            oci_cache = f"{REMOTE_SIF_CACHE_DIR}/.apptainer-cache"
            build_tmp = f"{REMOTE_SIF_CACHE_DIR}/.apptainer-tmp"
            env = (f"export APPTAINER_CACHEDIR={shlex.quote(oci_cache)} "
                   f"APPTAINER_TMPDIR={shlex.quote(build_tmp)}; ")
            login = registry_login(sif["ref"] if sif else image)
            build = (f"mkdir -p {oci_cache} {build_tmp} && {env}"
                     + _sif_fetch_script(image, sif, tmp, final, login))
            cmd = f"mkdir -p {REMOTE_SIF_CACHE_DIR} && flock {shlex.quote(lock)} -c {shlex.quote(build)}"
            run_logged(self._ssh_base(node) + [cmd], job_id,
                       input=f"{login[1]}\n" if login else None)
        else:
            self.log(f"[sif-cache] {node.name}: insufficient remote headroom for a direct pull "
                     f"({avail / 1e9:.1f}GB avail < {REMOTE_PULL_FLOOR_BYTES / 1e9:.1f}GB floor) — "
                     f"falling back to scp")
            local_image = ensure_local_sif(image, job_id)
            self._scp_to(node, local_image, tmp, job_id)
            place = f"test -f {final} || mv {tmp} {final}; rm -f {tmp}"
            cmd = f"mkdir -p {REMOTE_SIF_CACHE_DIR} && flock {shlex.quote(lock)} -c {shlex.quote(place)}"
            run_logged(self._ssh_base(node) + [cmd], job_id)
        return final

    def _run_launch(self, nodes: list[NodeRecord], job_id: str, spec: JobSpec,
                    remote_workdir: str, plan: dict | None = None) -> RunResult:
        """Multi-node launch: mpirun runs on the head VM (installed by the
        bootstrap role) and execs `apptainer exec <image> ...` per rank on
        every claimed node over ssh — the container never needs its own MPI
        launcher, only a matching libmpi. The image is staged onto every
        claimed node via _ensure_remote_sif — a shared, digest-keyed cache
        PER NODE (REMOTE_SIF_CACHE_DIR), not a fresh per-job copy: repeat jobs
        on a node that already has the digest cost zero transfer.

        `plan`: a resolved LaunchPlan dict (reconciler.py's _phase_plan) routes
        to _run_planned — per-rank rankfile/argv/env (or, for a single-rank
        launcher: single plan, a plain taskset'd script) compiled by
        launcher.for_plan(), instead of the one shared command below. None
        (no placement request) keeps this EXACT path, unchanged.

        Direct remote pull (skipping ensure_local_sif + scp entirely) was
        tried once before and reverted: apptainer's own `docker://` -> SIF
        build needs roughly 2-3x the final image size on the TARGET's disk at
        once (compressed OCI layers in its blob cache + the unpacked rootfs
        during conversion + the final SIF), not just the final size — it
        failed with "no space left on device" mid-unpack on a node that had
        comfortably enough free space for the final SIF alone. _ensure_remote_sif
        now makes that exact call itself per node (real headroom check before
        choosing pull vs. scp), so this call site no longer needs to pick a
        strategy — see its docstring for the decision."""
        # Same guard the single-node path applies (see _run's run_spec): only a
        # ref with a scheme has to be FETCHED and converted. An image that is
        # already a node-local path is what apptainer runs, so staging it asks
        # apptainer to build a SIF out of a SIF — which SUCCEEDS, and that is
        # the problem: it silently re-creates a multi-GB image under a hashed
        # cache name, once per node, for no benefit. Measured at 4.6 GB and
        # ~30s a node on the gtl-qwen SIF.
        #
        # The two paths had drifted — the guard was added to _run and not here
        # — so a locally-staged image took the cheap path at node_count 1 and
        # the expensive one above it. Resolving it once, before the loop, is
        # what keeps them from drifting again.
        remote_image = spec.image
        stage = spec.runtime != "docker" and "://" in spec.image
        for n in nodes:
            run_logged(self._ssh_base(n) + [f"mkdir -p {remote_workdir}"], job_id)
            if stage:
                remote_image = self._ensure_remote_sif(n, spec.image, job_id, spec.image_sif)
        head = nodes[0]

        if plan is not None:
            return self._run_planned(nodes, job_id, spec, remote_workdir, remote_image, plan)

        remote_hostfile = f"{remote_workdir}/hostfile"
        btl_inc, oob_inc = fabric_if_include(nodes)
        local_scratch = os.path.join(RUNS_DIR, job_id)
        os.makedirs(local_scratch, exist_ok=True)
        local_hostfile = os.path.join(local_scratch, "hostfile")
        with open(local_hostfile, "w") as f:
            for n in nodes:
                # mpi_ip: this is what a PEER orted dials, not the
                # orchestrator's ssh target (see NodeRecord.mpi_ip).
                f.write(f"{n.mpi_ip} slots=1\n")
        self._scp_to(head, local_hostfile, remote_hostfile, job_id)

        rank_spec = dataclasses.replace(spec, image=remote_image)
        # WHERE THE RANKS MEET. Only the launcher knows which node is rank 0 —
        # the hostfile above is written here, from this node list, in this
        # order — so publishing it is this layer's job, not the payload's. A
        # framework that rendezvouses over TCP (torch.distributed/NCCL, JAX,
        # DeepSpeed) needs exactly this one address and cannot derive it:
        # inside the container it can see its own MPI rank but not who rank 0
        # is. The hostfile itself is scp'd to the HEAD only, so a non-head rank
        # cannot read it either.
        #
        # mpi_ip, not ip: this is the address a PEER dials, and on a NAT'd
        # cloud the orchestrator's ssh target is not bound on the guest at all
        # (the same distinction the hostfile above already makes).
        #
        # The same value for every rank by definition, so it rides in the one
        # shared per-rank argv rather than needing the appfile path. The PORT
        # is deliberately not published: it is the payload's choice, and every
        # framework has a sane default.
        per_rank = container_argv(rank_spec, remote_workdir, spec.output_dir,
                                  extra_env={"MASTER_ADDR": head.mpi_ip},
                                  **_vendor_kw(job_gpu_vendor(nodes, spec)))
        # Same gap _run_planned already closes for a static-ssh head (see its
        # comment): mpirun runs ON the head here too, and a static-ssh box
        # never gets the libvirt fabric's default-`ssh`-just-works key — it
        # needs its own credential (the SAME key named in node.ssh_key, staged
        # at ~/.ssh/<basename> ON the head) to reach its siblings directly.
        # Confirmed live: without this, default rsh -> "Permission denied
        # (publickey)" (no usable default identity on the head for its
        # sibling's mpi_ip).
        mpirun_kwargs: dict = {}
        if head.provider == "static-ssh":
            mpirun_kwargs = static_ssh_mpirun_kwargs(head)
        if len(nodes) > 1:
            # btl/oob_tcp_if_include (above) only pins the classic TCP BTL/OOB
            # planes; an HPC-X image's UCX/UCC transport has its own device
            # selection UCX_NET_DEVICES/UCX_TLS (see 8c41148's fix to
            # _run_planned for the same gap). Confirmed live on this exact
            # path: on a box also running a kubelet/CNI (flannel.1/cni0), UCX
            # auto-picked the pod-network interface and advertised an address
            # the peer rank could never reach — segfault inside MPI_Init's
            # ucc_core_addr_exchange. Only safe to pin when every claimed node
            # shares the same interface name (a single mpirun -x broadcasts
            # one value to every rank); skip rather than pin the wrong node's
            # value if they ever differ.
            ifaces = {self._node_iface(n) for n in nodes}
            if len(ifaces) == 1:
                mpirun_kwargs["env_vars"] = {"UCX_NET_DEVICES": ifaces.pop(), "UCX_TLS": "tcp,sm,self"}
        argv = mpirun_argv(len(nodes), remote_hostfile, btl_inc, oob_inc, per_rank, **mpirun_kwargs)
        inner = " ".join(shlex.quote(a) for a in argv)
        stdout_log = f"{remote_workdir}/stdout.log"
        # Same reasoning as the single-node path: tee mpirun's combined output
        # (all ranks, since mpirun forwards each rank's stdout to the launching
        # process) into the head's workdir so collect() ships it to the drop-zone.
        remote = f"({inner}) 2>&1 | tee {stdout_log}; exit ${{PIPESTATUS[0]}}"
        self.log(f"[libvirt] ssh {head.name} (mpirun head, {len(nodes)} ranks): {inner}")
        rc = run_logged(self._ssh_base(head) + [remote], job_id, check=False)
        return RunResult(job_id, head.name, rc, remote_workdir, stdout_log,
                         note=f"mpirun np={len(nodes)} exit={rc}")

    def _run_planned(self, nodes: list[NodeRecord], job_id: str, spec: JobSpec,
                     remote_workdir: str, remote_image: str, plan: dict) -> RunResult:
        """The launcher.for_plan() path: per-rank rankfile/appfile/env (mpi) or
        a single taskset'd script (single-rank launcher: single) compiled from
        the resolved plan, `--report-bindings` captured for the receipt when
        the launcher has one, and (when the intent asks for it) a per-rank
        preflight probe run before the workload so the receipt has a real
        OS-level observation, not just the launcher's own claim."""
        from . import launcher as launcher_mod
        from .placement import LaunchPlan
        from .receipt import PLACEMENT_PROBE_PATH, build_receipt

        head = nodes[0]
        launch_plan = LaunchPlan.from_dict(plan)
        # mpi_ip: this feeds per-rank rankfile/appfile addressing — what a PEER
        # rank dials, not the orchestrator's ssh target (see NodeRecord.mpi_ip).
        node_ips = {n.name: n.mpi_ip for n in nodes}
        launcher_adapter = launcher_mod.for_plan(launch_plan, spec.launcher)
        # Checked BEFORE compiling: a capability gap should read as itself
        # ("this launcher cannot bind ranks to CPUs"), not as whatever a
        # half-rendered command does next.
        unmet = launcher_adapter.unsupported(launch_plan, spec.launch or {})
        if unmet:
            raise launcher_mod.LauncherUnsupported("; ".join(unmet))
        compile_kwargs: dict = {}
        if head.provider == "static-ssh":
            # mpirun runs ON the head (a static-ssh box, not our libvirt
            # fabric), so it needs its OWN credential to reach the other
            # claimed nodes directly over their mpi_ip — unlike libvirt VMs,
            # static-ssh nodes never get the ansible fabric key that makes
            # plain default `ssh` just work between them. Confirmed live:
            # default rsh -> "Host key verification failed" (no identity, no
            # known_hosts entry on the head for its siblings).
            # Convention: the SAME key named in node.ssh_key must also be
            # staged at ~/.ssh/<basename> ON the head (see
            # docs/09-multi-machine-cluster.md) — scp it there once per node.
            compile_kwargs = static_ssh_mpirun_kwargs(head)
        if len(nodes) > 1:
            # Cross-node MPI: pin BOTH transport families to the real cluster
            # fabric, not just whichever interface each library auto-selects.
            # The unplanned `_run_launch` path already did this for the classic
            # TCP BTL/OOB planes (see fabric_if_include); the planned path never
            # did, and separately, TCP BTL/OOB pinning alone doesn't reach UCX
            # (see _node_iface) — this suite's image (NVIDIA HPC-X) defaults to
            # UCX/UCC, which has its own device-selection mechanism. Confirmed
            # LIVE both were needed: `job-1e25ee9612ff` staged and launched
            # cleanly with neither applied, then both ranks crashed inside
            # MPI_Init's UCX/UCC transport setup on a shared box.
            btl_inc, oob_inc = fabric_if_include(nodes)
            mca = dict(compile_kwargs.get("mca") or {})
            mca.update({"btl": "tcp,self", "btl_tcp_if_include": btl_inc,
                       "oob_tcp_if_include": oob_inc})
            compile_kwargs["mca"] = mca
            compile_kwargs["node_ifaces"] = {n.name: self._node_iface(n) for n in nodes}
        # Which visible-devices variable (and apptainer GPU flag) each rank's
        # node needs. Passed only when some node is non-NVIDIA, so an all-NVIDIA
        # plan compiles through exactly the call it always did.
        gpu_vendors = {n.name: node_gpu_vendor(n) for n in nodes}
        if set(gpu_vendors.values()) != {"nvidia"}:
            compile_kwargs["gpu_vendors"] = gpu_vendors
        rendering = launcher_adapter.compile(launch_plan, spec, node_ips=node_ips,
                                             workdir=remote_workdir, image=remote_image,
                                             **compile_kwargs)

        require_preflight = bool(((spec.launch or {}).get("validation") or {})
                                 .get("require_preflight"))
        files = rendering.files
        if require_preflight:
            files = _with_preflight_probe(files, PLACEMENT_PROBE_PATH.read_text(), remote_workdir)

        # mpirun (on the head) reads the appfile/rankfile itself, so those two
        # only need to exist THERE. A per-rank script is `/bin/sh`'d via ssh
        # onto the rank's OWN node (the appfile's `--host`) — staging it only
        # on head left every non-head rank unable to find its own script,
        # found live against 2 real VMs: rank 1 on cluster-node-02 failed
        # with "cannot open .../launcher-rank-1.sh: No such file".
        rank_node = {r.global_rank: r.node for r in launch_plan.ranks}
        node_by_name = {n.name: n for n in nodes}
        local_scratch = os.path.join(RUNS_DIR, job_id)
        os.makedirs(local_scratch, exist_ok=True)
        for name, content in files.items():
            local_path = os.path.join(local_scratch, name)
            with open(local_path, "w") as f:
                f.write(content)
            m = re.match(r"launcher-rank-(\d+)\.sh$", name)
            target = node_by_name[rank_node[int(m.group(1))]] if m else head
            self._scp_to(target, local_path, f"{remote_workdir}/{name}", job_id)

        inner = " ".join(shlex.quote(a) for a in rendering.argv)
        stdout_log = f"{remote_workdir}/stdout.log"
        remote = f"({inner}) 2>&1 | tee {stdout_log}; exit ${{PIPESTATUS[0]}}"
        self.log(f"[libvirt] ssh {head.name} (mpirun head, planned, {len(launch_plan.ranks)} "
                f"rank(s)): {inner}")
        rc = run_logged(self._ssh_base(head) + [remote], job_id, check=False)

        # --report-bindings' output is interleaved into the same stream that
        # went to stdout_log; read it back rather than threading a second
        # capture path through run_logged (which only returns an exit code).
        combined = subprocess.run(self._ssh_base(head) + [f"cat {stdout_log}"],
                                  capture_output=True, text=True).stdout
        observations = (self._fetch_preflight_observations(nodes, remote_workdir)
                        if require_preflight else [])
        receipt = build_receipt(launch_plan, observations, binding_report=combined,
                                preflight_ran=require_preflight,
                                **({"gpu_vendors": gpu_vendors}
                                   if "gpu_vendors" in compile_kwargs else {}))
        self._stage_launch_artifacts(head, job_id, remote_workdir, spec.launch, plan, receipt)

        return RunResult(job_id, head.name, rc, remote_workdir, stdout_log,
                         note=f"mpirun np={len(launch_plan.ranks)} (planned) exit={rc}")

    def _fetch_preflight_observations(self, nodes: list[NodeRecord],
                                      remote_workdir: str) -> list[dict]:
        """Every rank writes its own preflight/rank-<N>.json on WHICHEVER node
        it actually landed on, not necessarily the head — collected here (not
        by collect(), which only pulls from head) since receipt.build_receipt
        needs them immediately, before teardown. A node with no such rank, or
        no preflight directory at all, contributes nothing (not an error)."""
        observations: list[dict] = []
        for n in nodes:
            proc = subprocess.run(
                self._ssh_base(n) +
                [f"for f in {remote_workdir}/preflight/*.json; do "
                 f"[ -f \"$f\" ] && echo ===RANK=== && cat \"$f\"; done 2>/dev/null"],
                capture_output=True, text=True)
            for chunk in proc.stdout.split("===RANK==="):
                chunk = chunk.strip()
                if not chunk:
                    continue
                try:
                    observations.append(json.loads(chunk))
                except json.JSONDecodeError:
                    continue
        return observations

    def _stage_launch_artifacts(self, head: NodeRecord, job_id: str, remote_workdir: str,
                                intent: dict | None, plan: dict, receipt) -> None:
        """Write launch-{intent,plan,receipt}.yaml into the SAME remote workdir
        collect() already scp's wholesale — the exact three filenames the
        child-cluster interface contract (and GTL's childcluster.py reader)
        expect beside stdout.log, with no change needed to collect() itself."""
        import yaml
        local_scratch = os.path.join(RUNS_DIR, job_id)
        artifacts = {"launch-intent.yaml": intent, "launch-plan.yaml": plan,
                    "launch-receipt.yaml": receipt.to_dict()}
        for name, doc in artifacts.items():
            local_path = os.path.join(local_scratch, name)
            with open(local_path, "w") as f:
                yaml.safe_dump(doc, f, sort_keys=False)
            self._scp_to(head, local_path, f"{remote_workdir}/{name}", job_id)

    def collect(self, nodes, job_id, spec, dest):
        head = nodes[0]
        remote_workdir = f"/tmp/cluster/{job_id}"
        os.makedirs(dest, exist_ok=True)
        # Drop the staged image (a ~5 GB SIF) + hostfile on the head BEFORE the
        # recursive scp — see _is_staging_artifact. scp -r has no exclude, and
        # the remote /tmp workdir is discarded when the VM is torn down, so
        # removing them here just keeps them out of the drop-zone (they filled
        # /home to 100% otherwise). The image is cached + regenerable.
        run_logged(self._ssh_base(head) +
                   [f"rm -f {remote_workdir}/*.sif {remote_workdir}/hostfile"],
                   job_id, check=False)
        user, key = node_ssh_id(head)
        # stdout.log is the drop-zone's one guaranteed artifact, and the remote
        # workdir is the only copy of it. A copy that failed must therefore never
        # pass for an empty result: seen live 2026-11-25, one transient "No route
        # to host" on a DO droplet made scp exit 255 here, the job went on to
        # `promoted`, and its drop-zone was empty. Retry a transient failure, and
        # refuse (fail the job, leaving the remote copy in place) if it persists.
        for attempt in range(1, COLLECT_ATTEMPTS + 1):
            rc = run_logged(["scp", "-i", key, "-o", "StrictHostKeyChecking=no",
                             "-o", "UserKnownHostsFile=/dev/null", *ssh_keepalive_opts(),
                             "-r", f"{user}@{head.ip}:{remote_workdir}/.", dest],
                            job_id, check=False)
            if os.path.isfile(os.path.join(dest, "stdout.log")):
                return dest
            if attempt < COLLECT_ATTEMPTS:
                time.sleep(COLLECT_RETRY_SECONDS * attempt)
        raise RuntimeError(
            f"collect: stdout.log never arrived from {head.name}:{remote_workdir} "
            f"after {COLLECT_ATTEMPTS} attempts (last scp exit {rc}); the result is "
            "still on the node")

    def probe_topology(self, node, job_id):
        # Same ssh reachability provision()/bootstrap() already proved for
        # this node — no new credential or connectivity path. Piped via stdin
        # (`sh -s`) rather than staged as a file: read-only, and the script is
        # small enough that a round trip to write+chmod+run+clean up a remote
        # file would be pure overhead. StaticSshAdapter inherits this as-is.
        proc = subprocess.run(self._ssh_base(node) + ["sh", "-s"],
                              input=PROBE_PATH.read_text(), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"topology probe failed on {node.name}: {proc.stderr.strip()}")
        return json.loads(proc.stdout)


class StaticSshAdapter(LibvirtAdapter):
    """A pre-provisioned, already-running SSH host joined as a plain CPU worker
    (e.g. an EC2 instance). It is reached over ssh + apptainer exactly like a
    libvirt VM, so run()/collect() (and the per-node ssh identity now honored by
    _ssh_base/_scp_to) are inherited UNCHANGED — the whole point is that the
    workload path was never libvirt-specific.

    What differs is lifecycle: the instance's existence is not ours to manage.
    provision/deprovision are no-ops (like LocalHostAdapter for the host — we
    neither boot nor destroy it), and bootstrap can't use the libvirt-derived
    inventory (gen-inventory.sh only knows about virsh domains). Following the
    golden rule that the cluster installs nothing on its own, bootstrap only
    VERIFIES the node is reachable and already has apptainer, failing closed if
    not — bake apptainer into the AMI (the pinned .deb, docs/07-ubuntu-setup.md)
    before joining the node, rather than having a job die later in run()."""
    name = "static-ssh"

    def provision(self, node, job_id):
        self.log(f"[static-ssh] {node.name} already up ({node.ip}) — no provisioning")

    def deprovision(self, node, job_id):
        self.log(f"[static-ssh] {node.name} left running (not ours to destroy)")

    def bootstrap(self, nodes, job_id):
        for n in nodes:
            self.log(f"[static-ssh] verifying {n.name} ({n.ip}): reachable + apptainer present")
            rc = run_logged(self._ssh_base(n) + ["command -v apptainer"], job_id, check=False)
            if rc != 0:
                raise RuntimeError(
                    f"static-ssh node {n.name} ({n.ip}): unreachable over ssh, or no "
                    "apptainer on PATH. Confirm the security group allows ssh from this "
                    "host and the cluster key is authorized, and bake apptainer into the "
                    "image (pinned .deb, docs/07-ubuntu-setup.md) before joining it.")
            if n.gpu and node_gpu_vendor(n) == "amd":
                # `apptainer --rocm` binds /dev/kfd + /dev/dri; without the
                # amdgpu kernel driver loaded there is nothing to bind, and the
                # job would start with no GPU instead of failing here.
                rc = run_logged(self._ssh_base(n) + ["test -c /dev/kfd && test -d /dev/dri"],
                                job_id, check=False)
                if rc != 0:
                    raise RuntimeError(
                        f"static-ssh node {n.name} ({n.ip}) is registered gpu_vendor: amd "
                        "but has no /dev/kfd + /dev/dri — the amdgpu driver is not loaded, "
                        "so apptainer --rocm has no GPU to give the job")


class KubernetesAdapter(ProviderAdapter):
    """A whole Kubernetes cluster as a backend, in one of two GPU modes
    (K8S_GPU_MODE / CLUSTER_K8S_GPU_MODE, "shared" default). Unlike every other
    adapter, a k8s registry "node" is a SLOT, not a machine: the cluster
    schedules its own pods, so the registry models the cluster as a small pool
    of interchangeable slots and each job claims one. The N-way parallelism a
    job asks for (spec.node_count) is realized INSIDE run() as a GANG of N pods.

    **"shared" mode** (today's original design, unchanged): N ranks share ONE
    physical GPU — KAI co-schedules them (an explicit PodGroup, minMember=N)
    and HAMi-core hard-caps each rank's VRAM via the `gpu-memory` annotation.
    This is the "multi-GPU on one GPU" simulator; faithful for
    topology/scheduling/init, not for throughput (the ranks time-slice one SM
    array). Stood up out of band by infra/k8s/setup.sh (KinD dev box).

    **"dedicated" mode**: a real multi-node cluster where every rank lands on
    its own real GPU via a plain `nvidia.com/gpu` resource request — no VRAM
    slicing, no gang scheduler, no KAI/HAMi at all. Stood up out of band by
    infra/k8s/setup-kubeadm.sh (real kubeadm cluster + nvidia-device-plugin).

    See docs/08-kubernetes-backend.md for both. Nothing here installs anything
    (golden rule) in either mode: the cluster (+ KAI/HAMi, or + the device
    plugin) is stood up out of band. provision/bootstrap only VERIFY the
    pieces exist and fail closed with a pointer if not. run() renders a
    Namespace + (PodGroup, "shared" only) + N Pods and applies them;
    collect() ships each rank's logs to the drop-zone; deprovision() deletes
    the job's namespace (leaving the cluster standing, exactly like
    LocalHost/StaticSsh leave their machine).

    The "shared"-mode manifest shape was verified live before it landed: a
    pre-created PodGroup + pods carrying the `pod-group-name` annotation bind
    to that gang (KAI's auto-grouper does NOT create per-pod groups instead),
    and HAMi injects CUDA_DEVICE_MEMORY_LIMIT per rank."""
    name = "k8s"

    def __init__(self, log=_log_stderr):
        self.log = log

    @staticmethod
    def _gpu_mode(spec: JobSpec | None = None) -> str:
        """"shared" or "dedicated". A job may override the cluster-wide
        CLUSTER_K8S_GPU_MODE via spec.params["gpu_mode"] — but only where a
        JobSpec is actually in hand (run()/_render_manifests()); provision()/
        bootstrap() run before a spec is claimed against a specific node and
        always check against the cluster-wide default, matching whatever the
        operator stood up out of band."""
        if spec is not None:
            return str(spec.params.get("gpu_mode", K8S_GPU_MODE))
        return K8S_GPU_MODE

    # ── kubectl plumbing ─────────────────────────────────────────────────
    @staticmethod
    def _context_of(node: NodeRecord) -> str:
        """Which kube-context this slot targets: its own if set (multi-cluster:
        an AWS worker's cluster vs the 5060 Ti's), else the global CLUSTER_K8S_CONTEXT."""
        return node.kube_context or K8S_CONTEXT

    def _kubectl_base(self, context: str = "") -> list[str]:
        return ["kubectl"] + (["--context", context] if context else [])

    def _kubectl(self, args: list[str], job_id: str, context: str = "", check: bool = True) -> int:
        """A kubectl call whose output streams live into the job's replay log
        (apply/delete/verify) — same treatment every other adapter's commands get."""
        return run_logged(self._kubectl_base(context) + args, job_id, check=check)

    def _kubectl_out(self, args: list[str], context: str = "") -> tuple[int, str]:
        """A kubectl call whose stdout we parse (polling phases, fetching logs) —
        captured, not streamed, so it doesn't spam the replay log every 5s."""
        proc = subprocess.run(self._kubectl_base(context) + args, capture_output=True, text=True)
        return proc.returncode, proc.stdout

    @staticmethod
    def _namespace(job_id: str) -> str:
        # job_id is `job-<12 hex>`, so this is a valid DNS-1123 label (<=63 chars).
        return f"{K8S_NAMESPACE_PREFIX}{job_id}"

    @staticmethod
    def _image_ref(image: str) -> str:
        """A JobSpec image for k8s must be an OCI ref containerd can pull. Accept
        a `docker://` ref (the same form apptainer takes) by stripping the scheme;
        reject a local .sif / path / other scheme with a clear message — the k8s
        backend pulls images, it can't run a host SIF."""
        ref = image[len("docker://"):] if image.startswith("docker://") else image
        if ref.endswith(".sif") or "://" in ref or ref.startswith(("/", "./", "../")):
            raise RuntimeError(
                f"k8s backend needs an OCI image ref (e.g. 'nvidia/cuda:12.6.3-base-ubuntu24.04' "
                f"or 'docker://…'), got {image!r} — it pulls via containerd, not a local SIF.")
        return ref

    # ── node lifecycle (verify only; the cluster is managed out of band) ──
    def provision(self, node, job_id):
        ctx = self._context_of(node)
        mode = self._gpu_mode()
        self.log(f"[k8s] verifying cluster reachable + {mode}-mode prerequisites up "
                 f"(slot {node.name}{f', context {ctx}' if ctx else ''})")
        if self._kubectl(["get", "nodes"], job_id, context=ctx, check=False) != 0:
            setup = "infra/k8s/setup.sh" if mode == "shared" else "infra/k8s/setup-kubeadm.sh"
            raise RuntimeError(
                f"k8s cluster unreachable (`kubectl {f'--context {ctx} ' if ctx else ''}get nodes` "
                f"failed). Stand it up first with {setup}, and set the slot's "
                "kube_context / CLUSTER_K8S_CONTEXT / KUBECONFIG if it isn't your current "
                "kube-context.")
        if mode == "shared":
            rc, out = self._kubectl_out(["get", "pods", "-n", "kai-scheduler",
                                         "--field-selector=status.phase=Running", "-o", "name"],
                                        context=ctx)
            if rc != 0 or not out.strip():
                raise RuntimeError(
                    "KAI scheduler is not Running in namespace 'kai-scheduler' — run "
                    "infra/k8s/setup.sh (installs KAI + the HAMi-core isolator).")
        else:
            rc, out = self._kubectl_out(["get", "nodes", "-o",
                "jsonpath={range .items[*]}{.status.allocatable.nvidia\\.com/gpu};{end}"],
                context=ctx)
            if rc != 0 or not any(v.strip() not in ("", "0") for v in out.split(";")):
                raise RuntimeError(
                    "no node advertises an allocatable 'nvidia.com/gpu' — run "
                    "infra/k8s/setup-kubeadm.sh (installs the nvidia-device-plugin) and confirm "
                    "the driver + container toolkit are present on the GPU workers.")

    def deprovision(self, node, job_id):
        ctx = self._context_of(node)
        ns = self._namespace(job_id)
        self.log(f"[k8s] deleting namespace {ns} (cascades its pods/PodGroup); cluster left standing")
        # --wait=false: teardown shouldn't block the tick on namespace GC; a
        # lingering terminating namespace doesn't affect a later job (each job
        # gets its own uniquely-named namespace).
        self._kubectl(["delete", "namespace", ns, "--ignore-not-found", "--wait=false"],
                      job_id, context=ctx, check=False)

    def bootstrap(self, nodes, job_id):
        # Verify the scheduling prerequisites exist. Installs NOTHING (golden
        # rule) — setup.sh/setup-kubeadm.sh owns the install; a missing piece
        # is a clear failure here, not a mysterious pod-never-schedules later.
        ctx = self._context_of(nodes[0])
        mode = self._gpu_mode()
        if mode != "shared":
            self.log(f"[k8s] verifying dedicated-GPU scheduling prerequisites"
                     f"{f' (context {ctx})' if ctx else ''}")
            rc, out = self._kubectl_out(["get", "pods", "-n", K8S_DEVICE_PLUGIN_NAMESPACE,
                                         "--field-selector=status.phase=Running", "-o", "name"],
                                        context=ctx)
            if rc != 0 or not out.strip():
                raise RuntimeError(
                    f"nvidia-device-plugin is not Running in namespace "
                    f"{K8S_DEVICE_PLUGIN_NAMESPACE!r} — run infra/k8s/setup-kubeadm.sh.")
            return
        self.log(f"[k8s] verifying scheduling prerequisites (queue={K8S_QUEUE}"
                 f"{f', context {ctx}' if ctx else ''})")
        for args, what in (
            (["get", "queue", K8S_QUEUE], f"KAI queue {K8S_QUEUE!r}"),
            (["get", "runtimeclass", "nvidia"], "RuntimeClass 'nvidia' (isolator injects it)"),
            (["get", "crd", "podgroups.scheduling.run.ai"], "the PodGroup CRD (KAI)"),
        ):
            if self._kubectl(args, job_id, context=ctx, check=False) != 0:
                raise RuntimeError(f"{what} not found — run infra/k8s/setup.sh")

    # ── workload lifecycle ────────────────────────────────────────────────
    def run(self, nodes, job_id, spec, plan=None):
        # `plan` never applies here: backend: k8s jobs are already refused
        # earlier (reconciler.py _phase_provision) if they carry a launch
        # block — the kubelet, not this cluster, owns in-pod CPU/GPU.
        require_nvidia(nodes, "k8s")
        slot = nodes[0]
        ctx = self._context_of(slot)
        workdir = os.path.join(RUNS_DIR, job_id)
        os.makedirs(workdir, exist_ok=True)
        if spec.is_dry_run:
            return RunResult(job_id, slot.name, None, workdir, note="no image -> dry-run")
        if spec.inputs:
            raise RuntimeError("backend k8s cannot stage job inputs yet — run this job on an "
                               "apptainer host or a slinky cluster")
        n = max(1, spec.node_count)                    # node_count == gang size here
        ns = self._namespace(job_id)
        mode = self._gpu_mode(spec)
        manifest = self._render_manifests(job_id, spec, n)
        manifest_path = os.path.join(workdir, "manifests.yaml")
        with open(manifest_path, "w") as f:
            f.write(manifest)
        if mode == "shared":
            declared_gpu_mem = spec.params.get("gpu_memory_mb", K8S_GPU_MEMORY_MB)
            self.log(f"[k8s] applying gang: ns={ns} minMember={n} image={self._image_ref(spec.image)} "
                     f"gpu-memory={declared_gpu_mem}MiB/rank queue={spec.params.get('queue', K8S_QUEUE)}"
                     f"{f' context={ctx}' if ctx else ''}")
        else:
            gpu_count = spec.params.get("gpu_count", K8S_GPU_COUNT)
            self.log(f"[k8s] applying dedicated-GPU gang: ns={ns} pods={n} "
                     f"image={self._image_ref(spec.image)} nvidia.com/gpu={gpu_count}/pod"
                     f"{f' context={ctx}' if ctx else ''}")
        self._kubectl(["apply", "-f", manifest_path], job_id, context=ctx)
        rc = self._await_gang(ns, n, job_id, ctx)
        stdout_path = self._capture_logs(ns, n, job_id, workdir, ctx)
        if mode == "shared" and spec.params.get("verify_gpu_memory"):
            self._build_gpu_memory_receipt(workdir, n, spec)
        return RunResult(job_id, slot.name, rc, workdir, stdout_path,
                         note=f"k8s gang np={n} (ns {ns}) exit={rc}")

    @staticmethod
    def _gpu_mem_for_rank(spec: JobSpec, i: int, n: int) -> str:
        """gpu_memory_mb may be one scalar (today's default — every pod gets
        the same value) or a list of exactly N values, one per rank. A
        mismatched list length fails the job before anything is applied,
        rather than silently reusing or truncating the declared policy."""
        declared = spec.params.get("gpu_memory_mb", K8S_GPU_MEMORY_MB)
        if isinstance(declared, list):
            if len(declared) != n:
                raise ValueError(
                    f"gpu_memory_mb is a list of {len(declared)} value(s) but this "
                    f"gang has {n} rank(s) — one entry per rank, or a single shared value")
            return str(declared[i])
        return str(declared)

    def _render_manifests(self, job_id: str, spec: JobSpec, n: int) -> str:
        """Render the Namespace + headless Service + (PodGroup, "shared" mode
        only) + N Pod docs for one gang. Pure (no cluster calls) so it's
        unit-testable. Both modes share the Namespace, headless Service, and
        distributed-rendezvous env (RANK, WORLD_SIZE, MASTER_ADDR=rank-0's
        FQDN, MASTER_PORT), so a real multi-rank workload (torchrun / c10d /
        NCCL-over-TCP / MPI-over-TCP) can form a communicator across the gang
        in either mode — not just N independent pods.

        **"shared" mode** (spec.params["gpu_mode"], default): pods ask for a
        GPU *fraction* via the `gpu-memory` annotation (NOT an `nvidia.com/gpu`
        resource request, which would consume the whole card), attach to an
        explicit PodGroup via `pod-group-name`, and are placed by KAI
        (`schedulerName`). `spec.params.verify_gpu_memory` (opt-in, default
        unset): prepends gpu-memory-probe.sh to each pod's command so the VRAM
        cap HAMi's isolator actually enforced is observable from inside the
        container. The pod spec (post-mutation) DOES reference it (`envFrom`
        a generated ConfigMap), but the resolved value — and whether
        libvgpu.so actually intercepted THIS process's CUDA calls with it — is
        only knowable from inside the running container (see the probe's own
        docstring). Requires `spec.command` to be set: there is nothing to
        prepend a probe onto an image's own entrypoint without overriding it.

        **"dedicated" mode**: no PodGroup, no KAI/HAMi annotations/label/
        schedulerName — each pod requests a whole real GPU via a plain
        `resources.requests/limits["nvidia.com/gpu"]` count
        (`spec.params["gpu_count"]`, default K8S_GPU_COUNT), scheduled by the
        cluster's default scheduler + the nvidia-device-plugin."""
        import yaml
        ns = self._namespace(job_id)
        image = self._image_ref(spec.image)
        mode = self._gpu_mode(spec)
        master_port = str(spec.params.get("master_port", K8S_MASTER_PORT))
        master_addr = f"rank-0.{K8S_RDZV_SERVICE}.{ns}.svc.cluster.local"
        docs: list[dict] = [
            {"apiVersion": "v1", "kind": "Namespace",
             "metadata": {"name": ns, "labels": {"outpost-job": job_id}}},
            # Headless Service: gives each pod (hostname=rank-<i>, subdomain=gang)
            # a DNS A record. publishNotReadyAddresses so ranks resolve during
            # startup rendezvous (the pods carry no readiness probe).
            {"apiVersion": "v1", "kind": "Service",
             "metadata": {"name": K8S_RDZV_SERVICE, "namespace": ns},
             "spec": {"clusterIP": "None", "publishNotReadyAddresses": True,
                      "selector": {"outpost-job": job_id},
                      "ports": [{"name": "rdzv", "port": int(master_port)}]}},
        ]

        if mode == "shared":
            pg_name = f"pg-{job_id}"
            queue = str(spec.params.get("queue", K8S_QUEUE))
            verify_gpu_memory = bool(spec.params.get("verify_gpu_memory"))
            if verify_gpu_memory and not spec.command:
                raise ValueError("verify_gpu_memory needs spec.command set — there is no "
                                 "entrypoint to prepend the probe onto otherwise")
            docs.append({"apiVersion": K8S_PODGROUP_APIVERSION, "kind": "PodGroup",
                        "metadata": {"name": pg_name, "namespace": ns},
                        "spec": {"minMember": n, "queue": queue}})
        else:
            gpu_count = str(spec.params.get("gpu_count", K8S_GPU_COUNT))

        for i in range(n):
            # order: sane defaults, then rendezvous, then the job's own env last
            # so a spec can override any of them.
            default_env = K8S_DEFAULT_ENV if mode == "shared" else {}
            merged = {**default_env,
                      "RANK": str(i), "WORLD_SIZE": str(n),
                      "MASTER_ADDR": master_addr, "MASTER_PORT": master_port,
                      **spec.env}
            env = [{"name": k, "value": v} for k, v in merged.items()]
            container: dict = {"name": "rank", "image": image,
                               "imagePullPolicy": "IfNotPresent", "env": env}
            if mode == "dedicated":
                container["resources"] = {"requests": {"nvidia.com/gpu": gpu_count},
                                          "limits": {"nvidia.com/gpu": gpu_count}}
            if spec.command:                            # else use the image entrypoint
                command = list(spec.command)
                if mode == "shared" and verify_gpu_memory:
                    probe = GPU_MEMORY_PROBE_PATH.read_text()
                    inner = " ".join(shlex.quote(a) for a in command)
                    command = ["sh", "-c", f"({probe}) 2>&1; exec {inner}"]
                container["command"] = command
            metadata = {
                "name": f"rank-{i}", "namespace": ns,
                "labels": {"outpost-job": job_id, "outpost-rank": str(i)},
            }
            pod_spec: dict = {"restartPolicy": "Never",
                              "hostname": f"rank-{i}", "subdomain": K8S_RDZV_SERVICE,
                              "containers": [container]}
            if mode == "shared":
                metadata["labels"]["kai.scheduler/queue"] = queue
                metadata["annotations"] = {"pod-group-name": pg_name,
                                          "gpu-memory": self._gpu_mem_for_rank(spec, i, n)}
                pod_spec["schedulerName"] = K8S_SCHEDULER
            docs.append({"apiVersion": "v1", "kind": "Pod",
                        "metadata": metadata, "spec": pod_spec})
        return yaml.safe_dump_all(docs, default_flow_style=False, sort_keys=False)

    def _await_gang(self, ns: str, n: int, job_id: str, context: str = "") -> int:
        """Poll until all N pods are terminal (Succeeded/Failed) or the run
        timeout elapses. Fail fast on an unrecoverable image/create error rather
        than waiting out the whole timeout. Returns the WORST rank exit code (0
        iff every rank succeeded) so the reconciler fails the job on any nonzero
        rank, exactly like a nonzero apptainer/mpirun exit on the other paths."""
        deadline = time.monotonic() + K8S_RUN_TIMEOUT_S
        while True:
            _, phase_out = self._kubectl_out(["get", "pods", "-n", ns, "-o",
                "jsonpath={range .items[*]}{.metadata.name}={.status.phase};{end}"], context=context)
            phases = dict(p.split("=", 1) for p in phase_out.strip(";").split(";") if "=" in p)
            _, wait_out = self._kubectl_out(["get", "pods", "-n", ns, "-o",
                "jsonpath={range .items[*]}{.metadata.name}="
                "{.status.containerStatuses[0].state.waiting.reason};{end}"], context=context)
            waiting = dict(w.split("=", 1) for w in wait_out.strip(";").split(";") if "=" in w)
            fatal = {p: r for p, r in waiting.items() if r in K8S_FATAL_WAIT_REASONS}
            terminal = {p: v for p, v in phases.items() if v in ("Succeeded", "Failed")}
            msg = f"[k8s] {ns}: {len(terminal)}/{n} pods terminal (phases={phases})"
            self.log(msg)
            append_job_log(job_id, f"{now_iso()} {msg}")
            if fatal:
                raise RuntimeError(f"k8s gang in {ns} has unrecoverable pod(s): {fatal} "
                                   "(check the image ref / pull access)")
            if len(phases) >= n and len(terminal) == len(phases):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"k8s gang in {ns} did not finish within "
                                   f"{K8S_RUN_TIMEOUT_S:.0f}s (phases={phases})")
            time.sleep(K8S_POLL_INTERVAL_S)
        _, code_out = self._kubectl_out(["get", "pods", "-n", ns, "-o",
            "jsonpath={range .items[*]}{.status.containerStatuses[0].state.terminated.exitCode}"
            ";{end}"], context=context)
        codes = [int(c) for c in code_out.strip(";").split(";") if c.strip().lstrip("-").isdigit()]
        return max(codes) if codes else 1              # no exit codes at all -> treat as failure

    def _capture_logs(self, ns: str, n: int, job_id: str, workdir: str, context: str = "") -> str:
        """Fetch each rank's logs into workdir: per-rank rank-<i>.log plus a
        concatenated stdout.log (the guaranteed egress artifact every adapter
        produces). Runs while the namespace still exists (collect precedes
        teardown), so the Succeeded pods' logs are still available."""
        combined = os.path.join(workdir, "stdout.log")
        with open(combined, "w") as agg:
            for i in range(n):
                pod = f"rank-{i}"
                _, out = self._kubectl_out(["logs", "-n", ns, pod], context=context)
                with open(os.path.join(workdir, f"{pod}.log"), "w") as rf:
                    rf.write(out)
                agg.write(f"=== {pod} ===\n{out}\n")
                append_job_log(job_id, f"{now_iso()} [k8s] {ns}/{pod} logs:\n{out}")
        return combined

    def _build_gpu_memory_receipt(self, workdir: str, n: int, spec: JobSpec) -> None:
        """Compare the declared per-rank gpu-memory policy against what
        gpu-memory-probe.sh actually observed inside each pod (already local —
        _capture_logs wrote rank-<i>.log before this runs; no extra kubectl
        round trip needed). Writes gpu-memory-receipt.yaml into workdir, which
        collect() already ships wholesale. A rank with no parseable probe line
        is recorded as unmatched, never silently skipped — same rule as
        receipt.py's build_receipt for the CPU/rankfile path."""
        import yaml
        ranks = []
        for i in range(n):
            declared_mb = int(self._gpu_mem_for_rank(spec, i, n))
            observed = None
            log_path = os.path.join(workdir, f"rank-{i}.log")
            if os.path.isfile(log_path):
                for line in open(log_path):
                    if line.startswith(_GPU_MEMORY_MARKER):
                        try:
                            observed = json.loads(line[len(_GPU_MEMORY_MARKER):].strip())
                        except json.JSONDecodeError:
                            observed = None
                        break
            observed_mb = observed.get("cuda_device_memory_limit_mb") if observed else None
            ranks.append({
                "rank": i, "declared_mb": declared_mb,
                "observed_mb": observed_mb,
                "observed_gpu_uuid": observed.get("gpu_uuid") if observed else None,
                "matched": observed_mb == declared_mb,
            })
        with open(os.path.join(workdir, "gpu-memory-receipt.yaml"), "w") as f:
            yaml.safe_dump({"ranks": ranks}, f, sort_keys=False)

    def collect(self, nodes, job_id, spec, dest):
        # The run already pulled every rank's logs into .var/runs/<job_id>; just
        # ship that workdir to the drop-zone (same copy pattern as LocalHost).
        workdir = os.path.join(RUNS_DIR, job_id)
        os.makedirs(dest, exist_ok=True)
        if os.path.isdir(workdir):
            for name in os.listdir(workdir):
                if _is_staging_artifact(name):
                    continue
                src = os.path.join(workdir, name)
                dst = os.path.join(dest, name)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)
        return dest


def slinky_image_ref(image: str) -> str:
    """A JobSpec image as an enroot/pyxis URI: `docker://reg/repo...` becomes
    `docker://reg#repo...` (enroot separates the registry with `#`). A path is
    an already-imported squashfs and passes through unchanged."""
    if image.startswith("/"):
        return image
    ref = image[len("docker://"):] if image.startswith("docker://") else image
    if "://" in ref or ref.endswith(".sif"):
        raise RuntimeError(
            f"slinky backend needs an OCI image ref or a squashfs path, got {image!r} "
            "(pyxis/enroot cannot run a SIF)")
    head, slash, rest = ref.partition("/")
    if slash and ("." in head or ":" in head or head == "localhost"):
        ref = f"{head}#{rest}"
    return f"docker://{ref}"


def slinky_squashfs_name(image: str) -> str:
    """Content-addressed cache name for an imported image: the digest when the
    ref pins one, else a hash of the whole ref."""
    m = re.search(r"@sha256:([0-9a-f]{64})", image)
    key = m.group(1) if m else hashlib.sha256(image.encode()).hexdigest()
    return f"{key}.sqsh"


def render_sbatch(job_id: str, spec: JobSpec, workdir: str, image: str,
                  partition: str = "", mpi: str = "pmix",
                  nodelist: tuple[str, ...] = (), gpus_per_node: int = 0) -> str:
    """The sbatch script for one job. Pure, so it is unit-testable.

    The workdir (on the shared filesystem) is bound at spec.output_dir and
    receives stdout.log, matching what every other adapter puts in a drop-zone.
    node_count is the Slurm node count. launcher: mpi starts one task per node
    under `srun --mpi`; launcher: single runs one task on the first node.

    With a nodelist (per-node slots), the job gets exactly those nodes, whole
    (`--exclusive`, every GPU on them), and rank i runs on nodelist[i]: srun's
    arbitrary distribution follows a hostfile written in that order."""
    n = max(1, spec.node_count)
    ntasks = n if spec.launcher == "mpi" else 1
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name=outpost-{job_id}",
             f"#SBATCH --nodes={n}",
             "#SBATCH --ntasks-per-node=1",
             f"#SBATCH --chdir={workdir}",
             f"#SBATCH --output={workdir}/stdout.log",
             "#SBATCH --open-mode=append"]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if nodelist:
        lines += [f"#SBATCH --nodelist={','.join(nodelist)}", "#SBATCH --exclusive"]
    if spec.gpu:
        gpus = gpus_per_node if nodelist and gpus_per_node else int(spec.params.get("gpu_count", 1))
        lines.append(f"#SBATCH --gres=gpu:{gpus}")
    if spec.params.get("time_limit"):
        lines.append(f"#SBATCH --time={spec.params['time_limit']}")
    lines.append("set -o pipefail")
    if nodelist:
        lines += [f"printf '%s\\n' {' '.join(shlex.quote(h) for h in nodelist[:ntasks])}"
                  f" > {shlex.quote(workdir)}/hostfile",
                  f"export SLURM_HOSTFILE={shlex.quote(workdir)}/hostfile",
                  f"export MASTER_ADDR={shlex.quote(nodelist[0])}"]
    else:
        lines += ['MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"',
                  "export MASTER_ADDR"]
    lines += [f"export MASTER_PORT={shlex.quote(str(spec.params.get('master_port', K8S_MASTER_PORT)))}",
              f"export WORLD_SIZE={ntasks}",
              # The container is the job's own image, with no Slurm tools to ask; the
              # batch script runs beside slurmd, so it names the version for the task.
              "SLURM_VERSION=\"$(scontrol --version 2>/dev/null | awk '{print $2}')\"",
              "export SLURM_VERSION"]
    env = {**(SLINKY_GPU_ENV if spec.gpu else {}), **spec.env}
    for k, v in env.items():
        lines.append(f"export {k}={shlex.quote(str(v))}")
    srun = ["srun", f"--ntasks={ntasks}"]
    if nodelist:
        srun.append("--distribution=arbitrary")
    if spec.launcher == "mpi":
        srun.append(f"--mpi={mpi}")
    srun += [f"--container-image={image}",
             f"--container-mounts=" + ",".join([f"{workdir}:{spec.output_dir}", *spec.mounts]),
             "--no-container-mount-home",
             f"--container-workdir={spec.output_dir}"]
    # Slurm numbers tasks as SLURM_PROCID/SLURM_LOCALID; the torch names, which
    # frameworks read, are set per task inside the container.
    rank = (["/bin/sh", "-c", SLINKY_RANK_SH, "outpost-rank"] if spec.launcher == "mpi" else [])
    lines.append(" ".join(shlex.quote(a) for a in srun + rank + list(spec.command)))
    return "\n".join(lines) + "\n"


def parse_sinfo_nodes(text: str) -> list[tuple[str, int]]:
    """[(slurm node, GPUs)] from `sinfo -h -N -o '%N|%G'`, sorted and
    de-duplicated (a node in two partitions is listed twice). Gres looks like
    `gpu:a10g:1(S:0)`, `gpu:2`, `gpu:a10g:1,shard:4` or `(null)`."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, gres = line.strip().partition("|")
        if not name:
            continue
        gpus = 0
        for item in re.sub(r"\([^)]*\)", "", gres).split(","):
            parts = item.split(":")
            if parts[0] == "gpu" and parts[-1].isdigit():
                gpus += int(parts[-1])
        out[name] = gpus
    return sorted(out.items())


def is_kubectl_transport_error(stderr: str) -> bool:
    """kubectl itself failing to reach the cluster or keep an exec stream
    open, as opposed to the command in the pod failing. Seen through a
    port-forwarded API server: "error: unexpected EOF", "lost connection"."""
    return any(m in stderr for m in KUBECTL_TRANSPORT_ERRORS)


def parse_slurm_job(text: str) -> tuple[str, str, int | None]:
    """(state, reason, exit_code) from `scontrol show job -o` output. The exit
    code is the first half of ExitCode=<code>:<signal>; a non-zero signal with
    a zero code is reported as 128+signal so it can never read as success."""
    fields = dict(m.groups() for m in re.finditer(r"(\w+)=(\S*)", text))
    state = fields.get("JobState", "")
    reason = fields.get("Reason", "")
    code = None
    if "ExitCode" in fields and ":" in fields["ExitCode"]:
        rc, sig = (int(x) for x in fields["ExitCode"].split(":", 1))
        code = rc or (128 + sig if sig else 0)
    return state, reason, code


class SlinkyAdapter(ProviderAdapter):
    """Run a job as a Slurm batch job on a Slinky (Slurm-on-Kubernetes) cluster.

    A slot is a concurrency bound on one cluster, the same as a k8s slot: the
    job claims one, and node_count becomes the Slurm node count. Everything goes
    through `kubectl exec` into a running login pod. The container runs under
    pyxis/enroot from a squashfs imported once per image digest onto the shared
    filesystem. Nothing here installs anything: provision/bootstrap only verify
    the cluster is there. See docs/11-slinky-backend.md."""
    name = "slinky"

    def __init__(self, log=_log_stderr):
        self.log = log

    @staticmethod
    def _context_of(node: NodeRecord) -> str:
        return node.kube_context or K8S_CONTEXT

    @staticmethod
    def _workdir(job_id: str) -> str:
        return f"{SLINKY_WORKDIR_ROOT}/{job_id}"

    def _kubectl_base(self, context: str) -> list[str]:
        return ["kubectl"] + (["--context", context] if context else [])

    def _exec(self, context: str, pod: str, script: str, job_id: str | None = None,
              input: str | None = None) -> tuple[int, str, str]:
        """Run a shell snippet in the login pod. A kubectl transport failure
        (the API connection or the exec stream dropping) is retried; the
        snippet itself failing is returned as-is. Only for snippets that are
        safe to run twice. With job_id, the command and output go to the
        job's replay log."""
        argv = self._exec_argv(context, pod, script, stdin=input is not None)
        for attempt in range(1, SLINKY_TRANSPORT_RETRIES + 1):
            proc = subprocess.run(argv, input=input, capture_output=True, text=True)
            if job_id:
                append_job_log(job_id, f"{now_iso()} $ {' '.join(shlex.quote(a) for a in argv)}\n"
                                       f"{proc.stdout}{proc.stderr}")
            if proc.returncode == 0 or not is_kubectl_transport_error(proc.stderr) \
                    or attempt == SLINKY_TRANSPORT_RETRIES:
                return proc.returncode, proc.stdout, proc.stderr
            self.log(f"[slinky] kubectl transport error ({proc.stderr.strip()[:120]}); "
                     f"retry {attempt}/{SLINKY_TRANSPORT_RETRIES - 1}")
            time.sleep(SLINKY_TRANSPORT_BACKOFF_S)
        raise AssertionError("unreachable")

    def _login_pod(self, context: str) -> str:
        argv = self._kubectl_base(context) + [
            "get", "pods", "-n", SLINKY_NAMESPACE, "-l", SLINKY_LOGIN_SELECTOR,
            "--field-selector=status.phase=Running", "-o", "name"]
        for attempt in range(1, SLINKY_TRANSPORT_RETRIES + 1):
            proc = subprocess.run(argv, capture_output=True, text=True)
            if proc.returncode == 0 or not is_kubectl_transport_error(proc.stderr):
                break
            if attempt < SLINKY_TRANSPORT_RETRIES:
                time.sleep(SLINKY_TRANSPORT_BACKOFF_S)
        pods = [p.split("/", 1)[-1] for p in proc.stdout.split() if p]
        if proc.returncode != 0 or not pods:
            raise RuntimeError(
                f"no Running Slinky login pod (namespace {SLINKY_NAMESPACE!r}, selector "
                f"{SLINKY_LOGIN_SELECTOR!r}{f', context {context}' if context else ''}): "
                f"{proc.stderr.strip() or 'none found'}. The cluster needs a LoginSet; set "
                "CLUSTER_SLINKY_NAMESPACE / CLUSTER_SLINKY_LOGIN_SELECTOR if it is installed "
                "elsewhere.")
        return sorted(pods)[0]

    @staticmethod
    def _slurm_nodes(nodes: list[NodeRecord]) -> tuple[tuple[str, ...], int]:
        """The Slurm nodes a job's per-node slots stand for, in rank order, and
        the GPUs per node; ((), 0) for a cluster-wide slot. Every slot of one
        job must be per-node with the same GPU count, or Slurm could not give
        each rank the same share."""
        named = [n.slurm_node for n in nodes]
        if not any(named):
            return (), 0
        if not all(named):
            raise RuntimeError(f"slots {[n.name for n in nodes]} mix per-node and cluster-wide "
                               "slinky slots; pin one kind")
        counts = {n.gpu_count for n in nodes}
        if len(counts) != 1:
            raise RuntimeError(f"slots {[n.name for n in nodes]} have different GPU counts "
                               f"{sorted(counts)}; a job's nodes must match")
        return tuple(named), counts.pop()

    def _exec_argv(self, context: str, pod: str, script: str, stdin: bool = False) -> list[str]:
        return self._kubectl_base(context) + (
            ["exec"] + (["-i"] if stdin else []) +
            ["-n", SLINKY_NAMESPACE, pod, "-c", SLINKY_LOGIN_CONTAINER, "--",
             "bash", "-lc", script])

    # ── node lifecycle (verify only) ─────────────────────────────────────
    def provision(self, node, job_id):
        ctx = self._context_of(node)
        pod = self._login_pod(ctx)
        self.log(f"[slinky] slot {node.name}: login pod {pod}"
                 f"{f' (context {ctx})' if ctx else ''}; checking slurmctld")
        self._wait_for_ctld(ctx, pod, job_id)

    def _wait_for_ctld(self, ctx: str, pod: str, job_id: str) -> None:
        """Return once slurmctld answers; give up after SLINKY_CTLD_GRACE_S."""
        deadline = time.monotonic() + SLINKY_CTLD_GRACE_S
        while True:
            rc, out, err = self._exec(ctx, pod, "scontrol ping", job_id)
            if rc == 0:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"slurmctld has not answered from {pod} for {SLINKY_CTLD_GRACE_S:.0f}s "
                    f"(`scontrol ping`: {(out + err).strip()[-200:]}) — check the Controller pod "
                    f"in namespace {SLINKY_NAMESPACE!r}")
            self.log(f"[slinky] slurmctld not answering from {pod}; waiting")
            time.sleep(SLINKY_POLL_INTERVAL_S)

    def bootstrap(self, nodes, job_id):
        ctx = self._context_of(nodes[0])
        pod = self._login_pod(ctx)
        checks = [
            (f"mkdir -p {shlex.quote(SLINKY_WORKDIR_ROOT)}/.images && "
             f"test -w {shlex.quote(SLINKY_WORKDIR_ROOT)}",
             f"{SLINKY_WORKDIR_ROOT} is not writable from the login pod — it must be on a "
             "filesystem every slurmd pod also mounts (set CLUSTER_SLINKY_WORKDIR_ROOT)"),
            ("srun --help | grep -q -- --container-image",
             "srun has no --container-image: pyxis is not loaded (plugstack.conf must "
             "include /usr/share/pyxis/*, and the slurmd/login images must be the pyxis "
             "variants)"),
        ]
        if SLINKY_PARTITION:
            checks.append((f"sinfo -h -p {shlex.quote(SLINKY_PARTITION)} -o %P | grep -q .",
                           f"partition {SLINKY_PARTITION!r} does not exist"))
        nodelist, _ = self._slurm_nodes(nodes)
        if nodelist:
            want = " ".join(shlex.quote(h) for h in nodelist)
            checks.append((f"for h in {want}; do st=$(sinfo -h -N -n \"$h\" -o %T | head -n1); "
                           f"case \"$st\" in ''|down*|drain*|fail*|unk*|not_resp*) "
                           f"echo \"$h: ${{st:-not a Slurm node}}\" >&2; exit 1;; esac; done",
                           f"a pinned Slurm node is missing or down ({', '.join(nodelist)}); if the "
                           "cluster's nodes were replaced, re-register with `add-slinky --per-node`"))
        for script, why in checks:
            rc, _, err = self._exec(ctx, pod, script, job_id)
            if rc != 0:
                raise RuntimeError(f"{why} ({err.strip()})" if err.strip() else why)

    def deprovision(self, node, job_id):
        ctx = self._context_of(node)
        try:
            pod = self._login_pod(ctx)
        except RuntimeError as e:
            self.log(f"[slinky] deprovision {job_id}: {e}")
            return
        # Release the slot only once Slurm has no job by this name: an scancel
        # sent while slurmctld is down is lost, and the job would keep the node.
        name = f"outpost-{job_id}"
        deadline = time.monotonic() + SLINKY_CTLD_GRACE_S
        while True:
            rc, out, err = self._exec(ctx, pod, f"scancel --name={name}; squeue -h -n {name} -o %i",
                                      job_id)
            if rc == 0 and not out.strip():
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Slurm still has {name} (job {out.strip() or '?'}) after "
                                   f"{SLINKY_CTLD_GRACE_S:.0f}s of scancel: {err.strip()[-200:]}")
            time.sleep(SLINKY_POLL_INTERVAL_S)
        if not SLINKY_KEEP_WORKDIR:
            self._exec(ctx, pod, f"rm -rf {shlex.quote(self._workdir(job_id))}", job_id)

    # ── workload lifecycle ────────────────────────────────────────────────
    def _stage_image(self, ctx: str, pod: str, image: str, job_id: str) -> str:
        """Import the image once per digest onto the shared filesystem and
        return the squashfs path. Done from the login pod (enroot runs there),
        so no slurmd pulls the image and every later job starts from the cache.
        The layer cache is shared too; only the unpack happens pod-locally.
        Safe to repeat: the import writes a per-job temp file and renames it."""
        if image.startswith("/"):
            return image
        images = f"{SLINKY_WORKDIR_ROOT}/.images"
        sqsh = f"{images}/{slinky_squashfs_name(image)}"
        tmp = f"{sqsh}.{job_id}.tmp"
        uri = slinky_image_ref(image)
        temp = shlex.quote(SLINKY_ENROOT_TEMP) if SLINKY_ENROOT_TEMP else ""
        mount = ""
        if SLINKY_ENROOT_TEMP_IMAGE and temp:
            img = shlex.quote(SLINKY_ENROOT_TEMP_IMAGE)
            mount = (f"exec 9>{img}.lock; flock 9; "
                     f"[ -e {img} ] || {{ truncate -s {SLINKY_ENROOT_TEMP_SIZE} {img} && "
                     f"mkfs.ext4 -q -F {img}; }}; "
                     f"mountpoint -q {temp} || mount -o loop,noinit_itable {img} {temp}; flock -u 9; ")
        if self._exec(ctx, pod, f"test -s {sqsh}", job_id)[0] == 0:
            self.log(f"[slinky] image cached: {sqsh}")
            return sqsh
        # enroot reads registry credentials only from $ENROOT_CONFIG_PATH/.credentials,
        # so the token goes into a private temp dir that is gone when the import ends.
        # Without CLUSTER_ECR_PROFILE the login pod's own ENROOT_CONFIG_PATH is used:
        # tashkil Slinky clusters keep a fresh ECR token there since 2026-10-19.
        login = registry_login(image) if ECR_PROFILE else None
        creds = ""
        if login:
            creds = (f'cfg=$(mktemp -d); trap \'rm -rf "$cfg"\' EXIT; read -r pw; '
                     f'(umask 077; printf "machine %s login %s password %s\\n" '
                     f'{shlex.quote(registry_host(image))} {shlex.quote(login[0])} "$pw" '
                     f'> "$cfg/.credentials"); export ENROOT_CONFIG_PATH="$cfg"; ')
        # One import at a time per cluster: the login pod's memory is limited
        # (2 GiB on tashkil Slinky), and two concurrent imports of an NGC image
        # got it OOM-killed (2026-10-20). A job that waited re-checks the cache,
        # so it reuses the squashfs the first one built.
        script = (f"set -e; mkdir -p {images}; exec 8>{images}/.import.lock; flock 8; "
                  f"if [ -s {sqsh} ]; then echo 'image cached: {sqsh}'; exit 0; fi; "
                  f"{creds}mkdir -p {images}/.cache {temp}; {mount}"
                  f"export ENROOT_CACHE_PATH={images}/.cache"
                  f"{f' ENROOT_TEMP_PATH={temp}' if temp else ''}; "
                  f"rm -f {tmp}; enroot import -o {tmp} {shlex.quote(uri)} && mv -f {tmp} {sqsh}")
        self.log(f"[slinky] staging {uri} -> {sqsh}")
        rc, _, _ = self._exec(ctx, pod, script, job_id,
                              input=f"{login[1]}\n" if login else None)
        if rc != 0:
            hint = ""
            if not login and _ECR_HOST_RE.match(registry_host(image)):
                hint = ("; it used the login pod's own registry credentials — on a cluster "
                        "without them, set CLUSTER_ECR_PROFILE")
            raise RuntimeError(f"enroot import of {uri} failed in {pod} (exit {rc}); the "
                               f"import output is in `cluster logs {job_id}`{hint}")
        return sqsh

    def _submit(self, ctx: str, pod: str, job_id: str, workdir: str, script: str) -> str:
        """sbatch the script and return the Slurm job id. Submitting is not
        safe to repeat, so after a transport failure the job is looked up by
        name first and only resubmitted if Slurm never got it."""
        q = shlex.quote(workdir)
        submit = (f"mkdir -p {q} && cat > {q}/launcher-slinky.sbatch "
                  f"&& sbatch --parsable {q}/launcher-slinky.sbatch")
        lookup = f"squeue -h -n outpost-{job_id} -o %i; sacct -n -X -P --name=outpost-{job_id} -o JobID"
        for attempt in range(1, SLINKY_TRANSPORT_RETRIES + 1):
            if attempt > 1:
                _, out, _ = self._exec(ctx, pod, lookup, job_id)
                found = [x for x in out.split() if x.isdigit()]
                if found:
                    self.log(f"[slinky] Slurm already has outpost-{job_id} as job {found[0]}")
                    return found[0]
            argv = self._exec_argv(ctx, pod, submit, stdin=True)
            proc = subprocess.run(argv, input=script, capture_output=True, text=True)
            append_job_log(job_id, f"{now_iso()} [slinky] sbatch rc={proc.returncode} "
                                   f"{proc.stdout.strip()} {proc.stderr.strip()}")
            if proc.returncode == 0:
                return proc.stdout.strip().split(";")[0]
            if not is_kubectl_transport_error(proc.stderr):
                raise RuntimeError(f"sbatch refused the job on {pod}: "
                                   f"{proc.stderr.strip() or proc.stdout.strip()}")
            time.sleep(SLINKY_TRANSPORT_BACKOFF_S)
        raise RuntimeError(f"could not reach {pod} to submit the job: {proc.stderr.strip()}")

    def run(self, nodes, job_id, spec, plan=None):
        require_nvidia(nodes, "slinky")
        slot = nodes[0]
        ctx = self._context_of(slot)
        local = os.path.join(RUNS_DIR, job_id)
        os.makedirs(local, exist_ok=True)
        if spec.is_dry_run:
            return RunResult(job_id, slot.name, None, local, note="no image -> dry-run")
        pod = self._login_pod(ctx)
        workdir = self._workdir(job_id)
        image = self._stage_image(ctx, pod, spec.image, job_id)
        spec = _staged(spec, f"{SLINKY_WORKDIR_ROOT}/.inputs",
                       lambda s, i: self._exec(ctx, pod, s, job_id, input=i)[0], self.log)
        nodelist, gpus = self._slurm_nodes(nodes)
        script = render_sbatch(job_id, spec, workdir, image, SLINKY_PARTITION, SLINKY_MPI,
                               nodelist, gpus)
        with open(os.path.join(local, "launcher-slinky.sbatch"), "w") as f:
            f.write(script)
        append_job_log(job_id, f"{now_iso()} [slinky] sbatch script:\n{script}")
        slurm_id = self._submit(ctx, pod, job_id, workdir, script)
        self.log(f"[slinky] submitted Slurm job {slurm_id} from {pod} (workdir {workdir})")
        with open(os.path.join(local, "slurm-job-id"), "w") as f:
            f.write(slurm_id + "\n")
        state, code = self._await(ctx, pod, slurm_id, job_id)
        stdout_path = os.path.join(local, "stdout.log")
        _, log_text, _ = self._exec(ctx, pod, f"cat {shlex.quote(workdir)}/stdout.log")
        with open(stdout_path, "w") as f:
            f.write(log_text)
        append_job_log(job_id, f"{now_iso()} [slinky] stdout.log:\n{log_text}")
        if state != "COMPLETED" and not code:
            code = 1
        return RunResult(job_id, slot.name, code, workdir, stdout_path,
                         note=f"slurm job {slurm_id} {state} exit={code}")

    def _await(self, ctx: str, pod: str, slurm_id: str, job_id: str) -> tuple[str, int | None]:
        deadline = time.monotonic() + SLINKY_RUN_TIMEOUT_S
        last = None
        unreadable_since = None
        while True:
            rc, out, err = self._exec(ctx, pod, f"scontrol show job -o {slurm_id}")
            if rc != 0 and is_kubectl_transport_error(err):
                # We cannot see the cluster, which says nothing about the job:
                # it runs under Slurm regardless, so keep polling until the run
                # timeout instead of spending the controller's grace on our link.
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Slurm job {slurm_id} could not be read before the run "
                                       f"timeout ({SLINKY_RUN_TIMEOUT_S:.0f}s): {err.strip()}")
                self.log(f"[slinky] job {slurm_id}: cluster unreachable ({err.strip()[:100]}); "
                         "still polling")
                time.sleep(SLINKY_POLL_INTERVAL_S)
                continue
            if rc != 0:
                # slurmctld down or restarting: the job keeps running under slurmd.
                # A job slurmctld no longer knows is answered, not an error here.
                now = time.monotonic()
                unreadable_since = unreadable_since or now
                if "Invalid job id" in err:
                    # slurmctld drops a finished job after MinJobAge; a poll that
                    # was cut off (say, by a dead tunnel) asks accounting instead.
                    finished = self._accounted(ctx, pod, slurm_id)
                    if finished:
                        self.log(f"[slinky] job {slurm_id}: {finished[0]} (from sacct)")
                        return finished
                if "Invalid job id" in err or now - unreadable_since >= SLINKY_CTLD_GRACE_S:
                    raise RuntimeError(f"cannot read Slurm job {slurm_id} from {pod}: "
                                       f"{err.strip()}")
                if now == unreadable_since:
                    self.log(f"[slinky] job {slurm_id}: slurmctld unreadable ({err.strip()[:120]}); "
                             "still polling")
                time.sleep(SLINKY_POLL_INTERVAL_S)
                continue
            unreadable_since = None
            state, reason, code = parse_slurm_job(out)
            if (state, reason) != last:
                msg = f"[slinky] job {slurm_id}: {state} ({reason})"
                self.log(msg)
                append_job_log(job_id, f"{now_iso()} {msg}")
                last = (state, reason)
            if state in SLINKY_TERMINAL_STATES:
                return state, code
            if state == "PENDING" and reason in SLINKY_FATAL_PENDING_REASONS:
                self._exec(ctx, pod, f"scancel {slurm_id}", job_id)
                raise RuntimeError(f"Slurm job {slurm_id} can never start: {reason}")
            if time.monotonic() >= deadline:
                self._exec(ctx, pod, f"scancel {slurm_id}", job_id)
                raise RuntimeError(f"Slurm job {slurm_id} did not finish within "
                                   f"{SLINKY_RUN_TIMEOUT_S:.0f}s (last state {state})")
            time.sleep(SLINKY_POLL_INTERVAL_S)

    def _accounted(self, ctx: str, pod: str, slurm_id: str) -> tuple[str, int | None] | None:
        """(state, exit code) of a finished job from slurmdbd, or None when
        accounting has no terminal record of it."""
        rc, out, _ = self._exec(ctx, pod, f"sacct -j {slurm_id} -X -n -P -o State,ExitCode")
        line = out.strip().splitlines()[0] if rc == 0 and out.strip() else ""
        if "|" not in line:
            return None
        state, exit_code = line.split("|", 1)
        state = state.split()[0]
        if state not in SLINKY_TERMINAL_STATES:
            return None
        _, _, code = parse_slurm_job(f"JobState={state} ExitCode={exit_code}")
        return state, code

    def collect(self, nodes, job_id, spec, dest):
        """Stream the shared workdir out of the login pod as a tar, keeping
        stdout.log and output_dir files and dropping staging artifacts. A
        stream cut by a transport failure is fetched again from the start."""
        import tarfile
        ctx = self._context_of(nodes[0])
        pod = self._login_pod(ctx)
        os.makedirs(dest, exist_ok=True)
        argv = self._exec_argv(ctx, pod, f"tar -C {shlex.quote(self._workdir(job_id))} -cf - .")
        for attempt in range(1, SLINKY_TRANSPORT_RETRIES + 1):
            append_job_log(job_id, f"{now_iso()} $ {' '.join(shlex.quote(a) for a in argv)}")
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                    for member in tar:
                        top = member.name.lstrip("./").split("/", 1)[0]
                        if not top or _is_staging_artifact(top):
                            continue
                        tar.extract(member, dest, filter="data")
            except tarfile.TarError as e:
                tar_error = str(e)
            else:
                tar_error = ""
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() == 0 and not tar_error:
                return dest
            if not is_kubectl_transport_error(err) or attempt == SLINKY_TRANSPORT_RETRIES:
                raise RuntimeError(f"collect from {pod} failed: {err.strip() or tar_error}")
            self.log(f"[slinky] collect cut off ({err.strip()[:120]}); retry {attempt}")
            time.sleep(SLINKY_TRANSPORT_BACKOFF_S)
        return dest
