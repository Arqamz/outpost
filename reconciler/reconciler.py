"""The reconcile loop: drive submitted jobs through the state machine.

`tick()` advances every actionable job by exactly one phase and returns how many
it moved (0 == quiescent). Each phase transition is guarded by states.py and
audit-logged. With execute=False (default) phases log their intent but touch no
infrastructure — the skeleton runs end-to-end with nothing launched.

Jobs are advanced CONCURRENTLY within a tick (one worker thread per job, capped
at CLUSTER_RECONCILE_WORKERS): a phase call blocks for as long as the real command
takes (a 10-20 minute apptainer/mpirun workload blocks for 10-20 minutes), and
without concurrency that would stall every other job in the pool behind it for
the whole tick. The node registry's claim/release and the store's writes are
already safe under concurrent callers (FileStore serializes via flock, Mongo via
find_one_and_update) — that's what a multi-process CLI already required, so
multiple threads in one process are no stricter a requirement.
"""
from __future__ import annotations
import concurrent.futures
import os
import sys
import time
from datetime import datetime, timezone

from . import launch_models, placement
from .adapter import (ProviderAdapter, NullAdapter, LibvirtAdapter,
                      LocalHostAdapter, StaticSshAdapter, KubernetesAdapter,
                      SlinkyAdapter, REPO_ROOT, LOGS_DIR, append_job_log)
from .audit import Audit
from .models import BACKEND_PROVIDERS, JobRecord, JobSpec, NodeRecord
from .registry import (  # NoCapacity: a submitted job waits, it doesn't fail
    NodeRegistry, NoCapacity, Unsatisfiable, _pinned_names)
from .states import JobState, NodeState, JOB_TERMINAL, assert_job
from .store import Store, now_iso
from .topology import normalize as normalize_topology

# Egress half of the open interface: collected artifacts land under here per job.
DROPZONE = os.environ.get("CLUSTER_DROPZONE") or os.path.join(REPO_ROOT, ".var", "dropzone")

# How long a job may sit retrying NoCapacity before it's failed cleanly instead
# of waiting forever (e.g. node_count bigger than the whole pool will ever have).
CAPACITY_WAIT_TIMEOUT_S = float(os.environ.get("CLUSTER_CAPACITY_WAIT_TIMEOUT", "600"))

# How long a resolved-but-unapproved plan (plan_status "ready") may sit in
# PLAN_READY before it's failed cleanly instead of holding its nodes forever —
# a human approval gate, unlike capacity, has no guarantee anyone is watching.
APPROVAL_WAIT_TIMEOUT_S = float(os.environ.get("CLUSTER_APPROVAL_WAIT_TIMEOUT", "3600"))


class ApprovalPending(Exception):
    """A resolved plan is waiting on `gtl approve` (plan_status == "ready").
    Not a job defect — the job stays in PLAN_READY, holding its nodes, and
    tick() retries next time, exactly like NoCapacity."""


def _launch_plannable(spec: JobSpec, backend: str = "") -> tuple[bool, str]:
    """Can this backend resolve+compile+verify a launch plan for this job shape?

    launcher: mpi -> any node_count (one rank per node/container, the shape
    the resolver was built for).
    launcher: single -> only node_count == 1: one container, one node — HPL's
    own internal mpirun (see hpl.py) only ever sees ONE container, so a plan
    resolved against >1 claimed node has no launch path that spans it.
    backend: k8s -> never: KubernetesAdapter.run() never consumes `plan` — the
    kubelet, not this resolver, owns in-pod CPU/GPU assignment.
    backend: slinky -> never: slurmd, not this resolver, binds the tasks.
    `backend` is the job's effective backend when it differs from spec.backend
    (a node_name pin onto a backend slot).
    """
    backend = backend or spec.backend
    if backend == "k8s":
        return False, ("backend: k8s does not consume a resolved launch plan — "
                        "in-pod CPU/GPU assignment is the kubelet's job, not this resolver's")
    if backend == "slinky":
        return False, ("backend: slinky does not consume a resolved launch plan — "
                        "Slurm binds the tasks inside its allocation")
    if spec.launcher == "mpi":
        return True, ""
    if spec.launcher == "single" and spec.node_count == 1:
        return True, ""
    return False, (f"launcher={spec.launcher!r} with node_count={spec.node_count} is not "
                   "a shape this backend resolves plans for (launcher: mpi at any "
                   "node_count, or launcher: single at node_count: 1, only)")

# Cap on how many jobs' phases run concurrently in one tick. Threads, not
# processes — each phase is I/O-bound (ssh/scp/subprocess), so this is cheap;
# it exists to bound simultaneous ssh/ansible load against the VM pool, not
# because the threads themselves are expensive.
RECONCILE_WORKERS = int(os.environ.get("CLUSTER_RECONCILE_WORKERS", "8"))

# Every job's narration line also lands here — one chronological, cross-job
# timeline (.var/logs/reconciler.log) alongside each job's own full transcript
# (.var/logs/<job_id>.log, written by adapter.run_logged / append_job_log).
GLOBAL_LOG = os.path.join(LOGS_DIR, "reconciler.log")


def log_stderr(msg: str) -> None:
    """Human/progress output goes to stderr so stdout stays machine-readable
    (e.g. `jid=$(cluster submit ...)` captures only the job-id), AND is
    appended to .var/logs/reconciler.log for replay after the terminal's gone."""
    print(msg, file=sys.stderr)
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        with open(GLOBAL_LOG, "a") as f:
            f.write(f"{now_iso()} {msg}\n")
    except OSError:
        pass


class Reconciler:
    def __init__(self, store: Store, execute: bool = False, log=log_stderr,
                 adapters: dict[str, ProviderAdapter] | None = None,
                 capacity_wait_timeout: float = CAPACITY_WAIT_TIMEOUT_S,
                 approval_wait_timeout: float = APPROVAL_WAIT_TIMEOUT_S,
                 max_workers: int = RECONCILE_WORKERS):
        self.store = store
        self.audit = Audit(store)
        self.registry = NodeRegistry(store, self.audit)
        self.execute = execute
        self.log = log
        self.capacity_wait_timeout = capacity_wait_timeout
        self.approval_wait_timeout = approval_wait_timeout
        self.max_workers = max_workers
        if adapters is None:
            if execute:
                # Real adapters, chosen per node by its provider (NodeRecord.adapter_key):
                # the control-plane host, a libvirt VM, or a static/EC2 ssh box.
                adapters = {"local": LocalHostAdapter(log), "libvirt": LibvirtAdapter(log),
                            "static-ssh": StaticSshAdapter(log), "k8s": KubernetesAdapter(log),
                            "slinky": SlinkyAdapter(log)}
            else:
                null = NullAdapter(log)          # dry-run: everything no-ops
                adapters = {"local": null, "libvirt": null, "static-ssh": null, "k8s": null,
                            "slinky": null}
        self.adapters = adapters

    def _backend_of(self, spec: JobSpec) -> str:
        """The backend a job runs on: spec.backend, or the provider of the
        backend slot its node_name pin names. A pin onto a slot is how a caller
        that only knows node names (GTL's deployment targets) reaches a whole
        cluster backend."""
        if spec.backend:
            return spec.backend
        names = _pinned_names(spec.params.get("node_name"))
        if names:
            providers = {n.name: n.provider for n in self.store.list_nodes()}
            kinds = {providers.get(name, "") for name in names}
            if len(kinds) == 1 and (kind := kinds.pop()) in BACKEND_PROVIDERS:
                return kind
        return ""

    def _slinky_claim_count(self, spec: JobSpec, names: list[str], ctx: str | None) -> int:
        """How many slinky slots a job claims: one cluster-wide slot, or one
        per-node slot per Slurm node (node_count of them). A pin naming per-node
        slots must name exactly node_count of them, on one cluster."""
        slots = {n.name: n for n in self.store.list_nodes() if n.provider == "slinky"}
        if names:
            pinned = [slots[x] for x in names if x in slots]
            if not any(n.slurm_node for n in pinned):
                if len(names) != 1:
                    raise ValueError(f"node_name pins {len(names)} cluster-wide slinky slots "
                                     f"({', '.join(names)}); a cluster-wide slot carries the whole "
                                     "job, so pin one (or register per-node slots)")
                return 1
            if len(names) != spec.node_count:
                raise ValueError(f"node_name pins {len(names)} per-node slinky slot(s) "
                                 f"({', '.join(names)}) but node_count is {spec.node_count}")
            if len({n.kube_context for n in pinned}) > 1:
                raise ValueError(f"node_name pins slinky slots on different clusters "
                                 f"({', '.join(names)}); one job runs on one cluster")
            return len(names)
        per_node = any(n.slurm_node for n in slots.values()
                       if ctx is None or n.kube_context == ctx)
        return spec.node_count if per_node else 1

    def _adapter_for(self, node: NodeRecord) -> ProviderAdapter:
        """A node's provider (its `adapter_key`) decides which adapter drives it."""
        return self.adapters[node.adapter_key]

    def _parallel_for_each(self, items: list, fn) -> None:
        """Run fn(item) for every item concurrently (capped at self.max_workers)
        and propagate the first exception once ALL items have been attempted —
        used for per-node work within a single job's phase (provision, teardown)
        so an N-node job doesn't pay N sequential rounds of e.g. an SSH-readiness
        wait when the nodes could just as well come up in parallel."""
        if not items:
            return
        workers = min(len(items), self.max_workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fn, items))

    def _capacity_wait_seconds(self, job: JobRecord) -> float:
        """How long this job has been sitting SUBMITTED, unable to claim nodes.
        created_at is stamped by the store on first write (submit()), so this
        covers the whole wait — not just since the most recent tick."""
        if not job.created_at:
            return 0.0
        return (datetime.now(timezone.utc) - datetime.fromisoformat(job.created_at)).total_seconds()

    def _approval_wait_seconds(self, job: JobRecord) -> float:
        """How long a plan has sat 'ready' awaiting `gtl approve`. updated_at is
        stamped on every store write, and _phase_plan's write of plan_status is
        the last one before the job starts waiting — the wait loop itself never
        writes while it has nothing new to say, so this timestamp holds still."""
        if not job.updated_at:
            return 0.0
        return (datetime.now(timezone.utc) - datetime.fromisoformat(job.updated_at)).total_seconds()

    # ── job state helper ──────────────────────────────────────────────────
    def _set_job(self, job: JobRecord, to: JobState, reason: str = "") -> None:
        frm = JobState(job.state)
        assert_job(frm, to)
        job.state = to.value
        self.store.put_job(job)
        self.audit.record("job", job.job_id, frm.value, to.value, reason)
        msg = f"[job {job.job_id}] {frm.value} -> {to.value}  {reason}"
        self.log(msg)
        append_job_log(job.job_id, f"{now_iso()} {msg}")

    # ── entrypoint used by the CLI ────────────────────────────────────────
    def submit(self, spec: JobSpec) -> str:
        job = JobRecord.create(spec)
        self.store.put_job(job)
        self.audit.record("job", job.job_id, "-", job.state, f"submitted: {spec.name}")
        append_job_log(job.job_id, f"{now_iso()} === job {job.job_id} submitted: "
                       f"{spec.name} (launcher={spec.launcher}, node_count={spec.node_count}, "
                       f"gpu={spec.gpu}, image={spec.image or '(dry-run)'}) ===")
        self.log(f"[job {job.job_id}] submitted ({spec.workload}, {spec.node_count} node/s)")
        return job.job_id

    # ── driver ────────────────────────────────────────────────────────────
    def tick(self) -> int:
        """Advance every actionable job by one phase, CONCURRENTLY — one worker
        thread per job (capped at self.max_workers). A slow job's phase call
        (a real 10-20 minute apptainer/mpirun run) blocks only its own thread
        within the tick, but tick() returns only once EVERY phase has, so the
        next tick waits for the slowest. That suits `reconcile --once` and the
        tests; the long-running loop uses pump(), which has no such barrier."""
        jobs = [j for j in self.store.list_jobs() if JobState(j.state) not in JOB_TERMINAL]
        if not jobs:
            return 0
        workers = min(len(jobs), self.max_workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(self._advance_one, jobs)
            return sum(1 for moved in results if moved)

    def _advance_one(self, job: JobRecord) -> bool:
        """One job's phase call plus its exception handling — the unit of work
        a tick() worker thread runs. Never raises: every outcome (advance,
        wait, timeout, fail) is handled here so pool.map can't abort early."""
        try:
            return self._advance(job)
        except Unsatisfiable as e:
            # Not contention: no node can serve this job however long it waits.
            # Fail it now. Retrying would hold the submission open for the whole
            # capacity timeout and then report the wrong reason.
            self._fail(job, str(e))
            return True
        except NoCapacity as e:
            # Pool contention, not a job defect — leave the job as-is (still
            # SUBMITTED, since _phase_provision only transitions on success)
            # and retry on the next tick instead of failing it. But a request
            # the pool can never satisfy (or one stuck behind permanent
            # contention) shouldn't wait forever — time it out instead.
            waited = self._capacity_wait_seconds(job)
            if waited > self.capacity_wait_timeout:
                self._fail(job, f"timed out after {waited:.0f}s waiting for capacity: {e}")
                return True
            self.log(f"[job {job.job_id}] waiting for capacity "
                     f"({waited:.0f}s/{self.capacity_wait_timeout:.0f}s): {e}")
            return False
        except ApprovalPending as e:
            # A human hasn't run `gtl approve` yet — not a job defect, and
            # unlike NoCapacity the job already holds its nodes, so waiting
            # costs the pool, not just this job. Time out rather than hold
            # capacity forever for an approval nobody is going to give.
            waited = self._approval_wait_seconds(job)
            if waited > self.approval_wait_timeout:
                self._fail(job, f"timed out after {waited:.0f}s waiting for plan approval: {e}")
                return True
            self.log(f"[job {job.job_id}] waiting for plan approval "
                     f"({waited:.0f}s/{self.approval_wait_timeout:.0f}s): {e}")
            return False
        except Exception as e:  # noqa: BLE001 — any other phase error is a clean job failure
            self._fail(job, f"{type(e).__name__}: {e}")
            return True

    def pump(self, pool: concurrent.futures.Executor,
             inflight: dict[str, concurrent.futures.Future]) -> int:
        """One non-blocking pass of the loop: reap the phase calls that finished,
        then start a phase call for every actionable job that has none running.
        Returns how many jobs the reaped calls moved.

        tick() is a barrier: its pool is joined before it returns, so the next
        tick, and with it a job submitted meanwhile or the teardown of a job whose
        run just ended, waits for the SLOWEST phase in flight (a 20 minute
        training run held a 2 minute benchmark's teardown, and every new
        submission, for those 20 minutes). Here a job's next phase starts as soon
        as its own previous one returns, whatever the others are doing."""
        moved = 0
        for job_id, fut in list(inflight.items()):
            if fut.done():
                del inflight[job_id]
                if fut.result():  # _advance_one never raises
                    moved += 1
        # Every actionable job is queued, never just the first max_workers: the
        # pool bounds concurrency and runs the overflow FIFO. Capping here handed
        # every slot, every pass, to the same head-of-list jobs waiting for
        # capacity, and a runnable job behind them never started.
        for job in self.store.list_jobs():
            if job.job_id in inflight or JobState(job.state) in JOB_TERMINAL:
                continue
            inflight[job.job_id] = pool.submit(self._advance_one, job)
        return moved

    def run_forever(self, interval: float = 2.0, stop=None) -> None:
        """Drive every job until `stop` (a threading.Event, for tests) is set.
        Sleeps `interval` only after a pass that moved nothing, as tick() did."""
        self.log(f"[reconciler] loop start (execute={self.execute}, adapters={sorted(self.adapters)})")
        inflight: dict[str, concurrent.futures.Future] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            while stop is None or not stop.is_set():
                if self.pump(pool, inflight) == 0:
                    time.sleep(interval)

    def _advance(self, job: JobRecord) -> bool:
        state = JobState(job.state)
        handler = {
            JobState.SUBMITTED:     self._phase_provision,
            JobState.PROVISIONING:  self._phase_bootstrap,
            JobState.BOOTSTRAPPING: self._phase_plan,
            JobState.PLAN_READY:    self._phase_await_approval,
            JobState.RUNNING:       self._phase_collect,
            JobState.COLLECTING:    self._phase_teardown,
            JobState.TEARDOWN:      self._phase_validate,
            JobState.VALIDATING:    self._phase_promote,
        }.get(state)
        if handler is None:
            return False
        handler(job)
        return True

    # ── phases (each leaves `job` in the next state) ──────────────────────
    # Dry-run vs execute lives entirely in which adapter is wired (Null vs real),
    # so the phases just call the adapter unconditionally.
    def _phase_provision(self, job: JobRecord) -> None:
        spec = JobSpec.from_dict(job.spec)
        # hybrid only makes sense as a multi-node mpirun; anything else would
        # claim mixed pools with no launch path that can span them.
        if spec.hybrid and (spec.launcher != "mpi" or spec.node_count < 2):
            raise ValueError("hybrid: true requires launcher: mpi and node_count >= 2")
        # Refuse a placement request we cannot resolve BEFORE claiming anything —
        # same reasoning as the hybrid check above: a job shape this backend can't
        # execute should never hold capacity while it fails.
        unsupported = launch_models.unsupported_reason(spec.launch)
        if unsupported:
            raise ValueError(unsupported)
        # _phase_plan (placement.resolve + launcher.for_plan, wired below)
        # targets launcher: mpi (any node_count — one rank per node/container)
        # and launcher: single at node_count: 1 (one container, one node —
        # HPL's own internal mpirun, see hpl.py, only ever sees ONE container).
        # backend: k8s is further out still: the kubelet, not this cluster,
        # owns in-pod CPU/GPU assignment. Everything else still refuses loudly
        # rather than run the requested placement silently ignored.
        backend = self._backend_of(spec)
        if spec.launch is not None:
            ok, reason = _launch_plannable(spec, backend)
            if not ok:
                raise ValueError(
                    f"spec.launch was supplied, but {reason}. Refusing rather than "
                    "running the benchmark with the requested placement silently "
                    "ignored.")
        # Claim BEFORE transitioning state: if the pool can't cover this job
        # (NoCapacity), the job must stay untouched in SUBMITTED so tick()'s
        # wait-and-retry path has something to retry — not a half-provisioned
        # job stuck with no assigned_nodes.
        if backend == "slinky":
            # A cluster-wide slot (a concurrency bound, Slurm picks the nodes)
            # or one per-node slot per Slurm node. params.node_name pins exact
            # slots, params.slinky_context a cluster.
            target_node = spec.params.get("node_name") or None
            target_ctx = spec.params.get("slinky_context") or None
            claimed_n = self._slinky_claim_count(spec, _pinned_names(target_node), target_ctx)
            kind = (f"slinky (nodes x{spec.node_count}"
                    f"{f' @ {target_node or target_ctx}' if target_node or target_ctx else ''})")
            nodes = self.registry.claim(job.job_id, claimed_n, backend="slinky",
                                        kube_context=target_ctx, node_name=target_node)
        elif spec.backend == "k8s":
            # A k8s job claims exactly ONE slot (the whole cluster is modelled as
            # a small pool of interchangeable k8s slots); node_count is the gang
            # size, realized as N pods inside the KubernetesAdapter's run().
            # params.k8s_context optionally pins the job to one cluster (e.g. the
            # 48GB A100 vs the 16GB 5060 Ti) when several are registered.
            target_ctx = spec.params.get("k8s_context") or None
            kind = f"k8s (gang x{spec.node_count}{f' @ {target_ctx}' if target_ctx else ''})"
            nodes = self.registry.claim(job.job_id, 1, backend="k8s", kube_context=target_ctx)
            claimed_n = 1
        else:
            # params.node_name pins the claim to exact static-ssh/host node(s) by
            # name (e.g. specific Nebius/AWS boxes) instead of whichever nodes in
            # the pool happen to be free — same opaque-passthrough mechanism as
            # params.k8s_context above, just for the VM/host pool. One name, or
            # `node_count` names (comma-separated or a list) for a multi-node job
            # that must land on those exact machines. A pin never degrades to a
            # pool claim: if the node is busy the job waits for it.
            target_node = spec.params.get("node_name") or None
            kind = (f"hybrid (1 GPU + {spec.node_count - 1} CPU)" if spec.hybrid
                    else ("GPU" if spec.gpu else "CPU"))
            if target_node:
                kind += f" @ {target_node}"
            nodes = self.registry.claim(job.job_id, spec.node_count,
                                        require_gpu=spec.gpu, hybrid=spec.hybrid,
                                        node_name=target_node,
                                        min_host_memory=spec.host_memory_bytes)
            claimed_n = spec.node_count
        self._set_job(job, JobState.PROVISIONING, f"claimed {claimed_n} {kind} node(s)")
        job.assigned_nodes = [n.node_id for n in nodes]
        self.store.put_job(job)

        def _provision_one(n: NodeRecord) -> None:
            self._adapter_for(n).provision(n, job.job_id)  # blocks until truly reachable
            self.registry.advance(n.node_id, NodeState.PROVISIONED, "provisioned")

        self._parallel_for_each(nodes, _provision_one)

    def _phase_bootstrap(self, job: JobRecord) -> None:
        self._set_job(job, JobState.BOOTSTRAPPING, "bootstrapping node(s)")
        nodes = [self.store.get_node(nid) for nid in job.assigned_nodes]
        # Group by adapter INSTANCE, not by nodes[0]: a hybrid job's host and VM
        # subsets each need their own bootstrap call (ansible --limit must never
        # see cluster-host — it isn't in the inventory), while dry-run — where
        # both keys are wired to the one NullAdapter — still makes a single call.
        groups: dict[int, tuple[ProviderAdapter, list[NodeRecord]]] = {}
        for n in nodes:
            a = self._adapter_for(n)
            groups.setdefault(id(a), (a, []))[1].append(n)
        for adapter, subset in groups.values():
            adapter.bootstrap(subset, job.job_id)
        for nid in job.assigned_nodes:
            self.registry.advance(nid, NodeState.READY, "bootstrapped")

    def _probe_topology(self, node: NodeRecord, job_id: str):
        """Get one allocated node's topology and normalize it.

        Delegates the actual probing to the node's OWN adapter
        (adapter.probe_topology) — same reason run()/collect() do: there is no
        separate executor abstraction here, reaching a node is always the
        adapter's job, never reconciler.py reaching for ssh/subprocess itself.
        This is what makes it fake-able in tests the same way run() already is.
        """
        raw = self._adapter_for(node).probe_topology(node, job_id)
        # The probe sees which GPU stack the node really has. If that is not
        # what the node was registered as, the plan would pin AMD UUIDs through
        # CUDA_VISIBLE_DEVICES (or the reverse) and the job would get no GPU;
        # refuse here, naming the fix, instead.
        probed = raw.get("gpu_vendor") or ("nvidia" if raw.get("gpus") else None)
        registered = getattr(node, "gpu_vendor", "") or "nvidia"
        if node.gpu and probed and probed != registered:
            raise RuntimeError(
                f"{node.name} is registered gpu_vendor: {registered} but its topology probe "
                f"found {probed} GPUs — re-register it (remove-node, then add-node with "
                f"gpu_vendor: {probed})")
        return normalize_topology(raw, node.name)

    def _phase_plan(self, job: JobRecord) -> None:
        """Resolve spec.launch against the topology actually allocated.

        OPT-IN ONLY: a job with no placement request, or on a shape this
        cluster does not resolve plans for yet (enforced earlier, in
        _phase_provision, and re-checked here defensively via the same
        _launch_plannable helper), skips PLANNING/PLAN_READY entirely and runs
        exactly the path it always did — _phase_run, unchanged.
        """
        spec = JobSpec.from_dict(job.spec)
        if spec.launch is None or not _launch_plannable(spec, self._backend_of(spec))[0]:
            self._phase_run(job)
            return
        self._set_job(job, JobState.PLANNING, "resolving placement against allocated topology")
        nodes = [self.store.get_node(nid) for nid in job.assigned_nodes]
        topologies = [self._probe_topology(n, job.job_id) for n in nodes]
        plan = placement.resolve(spec.launch, topologies)
        job.plan = plan.to_dict()
        # auto (the schema default) needs no human — the caller already
        # reviewed the INTENT (invariant 3 in the contract); manual parks the
        # RESOLVED PLAN for a human to look at before it runs (gtl plan-show).
        approval = spec.launch.get("approval", "auto")
        job.plan_status = "approved" if approval == "auto" else "ready"
        self.store.put_job(job)
        self._set_job(job, JobState.PLAN_READY,
                      f"plan resolved ({len(plan.ranks)} rank(s)), plan_status={job.plan_status}")

    def _phase_await_approval(self, job: JobRecord) -> None:
        """PLAN_READY is a parking state, not a phase with its own work: the
        resolve already happened in _phase_plan. This just re-checks
        plan_status every tick without re-probing or re-resolving anything."""
        if job.plan_status == "ready":
            raise ApprovalPending(
                f"job {job.job_id} plan is ready and awaiting `gtl approve`")
        self._phase_run(job)

    def _phase_run(self, job: JobRecord) -> None:
        spec = JobSpec.from_dict(job.spec)
        self._set_job(job, JobState.RUNNING, f"running '{spec.image or 'dry-run'}'")
        nodes = [self.store.get_node(nid) for nid in job.assigned_nodes]
        for nid in job.assigned_nodes:
            self.registry.advance(nid, NodeState.BUSY, "job running")
        result = self._adapter_for(nodes[0]).run(nodes, job.job_id, spec, plan=job.plan)
        job.run = result.to_dict()
        self.store.put_job(job)
        # A non-zero container exit is a clean job failure (tick() catches it).
        if result.exit_code not in (None, 0):
            raise RuntimeError(f"workload exited {result.exit_code}")

    def _phase_collect(self, job: JobRecord) -> None:
        if job.run is None:
            # _phase_run is the ONLY place job.run is set, right after
            # adapter.run() returns. A RUNNING job with no run result means
            # the reconciler process that launched it died before
            # adapter.run() ever returned — the RUNNING dispatch entry maps
            # here (not back to _phase_run) deliberately, since blindly
            # re-running could duplicate a workload still in flight on the
            # remote nodes. But collecting anyway would silently promote a
            # job that may never have actually run: refuse instead, the same
            # rule this repo applies everywhere else (a declared-but-
            # uncaptured result is a bug, not something to paper over).
            # Found live: a killed reconcile tick left a job "promoted" with
            # an empty drop-zone and no launch-receipt.yaml.
            raise RuntimeError(
                "job is RUNNING but has no run result recorded — the process "
                "that launched it likely died before the workload finished; "
                "refusing to collect an unverified result rather than "
                "promoting a job that may never have actually run")
        spec = JobSpec.from_dict(job.spec)
        self._set_job(job, JobState.COLLECTING, "collecting artifacts to drop-zone")
        nodes = [self.store.get_node(nid) for nid in job.assigned_nodes]
        dest = os.path.join(DROPZONE, job.job_id)
        job.drop_path = self._adapter_for(nodes[0]).collect(nodes, job.job_id, spec, dest)
        self.store.put_job(job)

    def _phase_teardown(self, job: JobRecord) -> None:
        self._set_job(job, JobState.TEARDOWN, "tearing down nodes")
        nodes = [self.store.get_node(nid) for nid in job.assigned_nodes]

        def _teardown_one(n: NodeRecord) -> None:
            self.registry.advance(n.node_id, NodeState.DRAINING, "draining")
            self._adapter_for(n).deprovision(n, job.job_id)
            self.registry.release(n.node_id, "returned to pool")

        self._parallel_for_each(nodes, _teardown_one)

    def _phase_validate(self, job: JobRecord) -> None:
        self._set_job(job, JobState.VALIDATING, "running gates")

    def _phase_promote(self, job: JobRecord) -> None:
        # Real gate logic lands with the parsers; skeleton promotes cleanly.
        self._set_job(job, JobState.PROMOTED, "gates passed (skeleton)")

    # ── failure handling ──────────────────────────────────────────────────
    def _fail(self, job: JobRecord, reason: str, bad_nodes: list[str] | None = None) -> None:
        bad = set(bad_nodes or [])
        job.error = reason
        for nid in job.assigned_nodes:
            if nid in bad:
                self.registry.quarantine(nid, f"failed job {job.job_id}: {reason}")
            else:
                # Healthy node not implicated -> tear the VM down and return to
                # pool. Deprovision, not just release: the pool is ephemeral (see
                # _phase_teardown), so releasing the claim WITHOUT destroying the
                # VM orphans a running domain that no job owns and nothing later
                # tears down. deprovision is wrapped so a teardown error on the
                # failure path never masks the job's real failure reason.
                node = self.store.get_node(nid)
                if node and NodeState(node.state) not in (NodeState.AVAILABLE, NodeState.QUARANTINED):
                    try:
                        self._adapter_for(node).deprovision(node, job.job_id)
                    except Exception as e:  # noqa: BLE001 — keep the original failure
                        self.log(f"[reconciler] post-failure deprovision of {nid} "
                                 f"failed (VM may need manual cleanup): {e}")
                    self.registry.release(nid, f"released after job {job.job_id} failure")
        self._set_job(job, JobState.FAILED, reason)

    def handle_node_failure(self, node_id: str, reason: str = "injected failure") -> None:
        """Invoked by the failure-injection harness. Quarantine the node and fail
        its owning job cleanly."""
        node = self.store.get_node(node_id)
        if node is None:
            self.log(f"[reconciler] node {node_id} unknown"); return
        owner = node.owner_job
        if owner:
            job = self.store.get_job(owner)
            if job and JobState(job.state) not in JOB_TERMINAL:
                # _fail quarantines the bad node itself (avoids double-quarantine).
                self._fail(job, f"node {node.name} failed: {reason}", bad_nodes=[node_id])
                return
        # No active owner -> quarantine the node directly.
        self.registry.quarantine(node_id, reason)


def clear_jobs(store: Store, force: bool = False) -> dict:
    """Wipe job history for a clean slate (demo reset) — NOT part of the open
    interface, an operator/demo convenience. Clears jobs + audit, resets
    every node to AVAILABLE (owner_job=None), and deletes every replay log file
    under .var/logs/. The node pool's topology (which nodes exist, their
    capabilities) is untouched — only history and ownership.

    Refuses (cleared=False) if any job is still non-terminal, since deleting an
    in-flight job's record would orphan whatever real infrastructure it's still
    driving (a VM mid-boot, a container mid-run) with no owning record left to
    finish or clean it up. force=True clears anyway — only do this once you've
    confirmed nothing you care about is actually still running (e.g. after a
    `cluster-down`, or when you know the "active" jobs are just stale demo
    leftovers, not real work)."""
    jobs = store.list_jobs()
    active = [j for j in jobs if JobState(j.state) not in JOB_TERMINAL]
    if active and not force:
        return {"cleared": False,
                "active": [{"job_id": j.job_id, "state": j.state} for j in active]}

    nodes_reset = 0
    for n in store.list_nodes():
        if n.state != NodeState.AVAILABLE.value or n.owner_job:
            n.state = NodeState.AVAILABLE.value
            n.owner_job = None
            store.put_node(n)
            nodes_reset += 1

    store.clear_jobs()

    logs_removed = 0
    if os.path.isdir(LOGS_DIR):
        for fn in os.listdir(LOGS_DIR):
            os.remove(os.path.join(LOGS_DIR, fn))
            logs_removed += 1

    return {"cleared": True, "jobs_removed": len(jobs), "logs_removed": logs_removed,
            "nodes_reset": nodes_reset, "forced_active": len(active)}
