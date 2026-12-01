"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Size for the estimated arrival rate and the queue at worker readiness."""
    current = obs.ready + obs.starting
    previous_t, previous_waiting, previous_ready = mem.get(
        "sample", (obs.t - DECIDE_EVERY, 0, obs.ready)
    )
    mem["sample"] = (obs.t, obs.waiting, obs.ready)

    if not obs.waiting:
        idle_since = mem.setdefault("idle_since", obs.t)
        stabilization = max(2 * DECIDE_EVERY, min(obs.cold_s, 3 * DECIDE_EVERY))
        if obs.starting or obs.t - idle_since < stabilization:
            return max(MIN_WORKERS, current)
        return max(MIN_WORKERS, current - max(1, current // 3))

    mem.pop("idle_since", None)
    elapsed = max(1, obs.t - previous_t)
    queue_growth = (obs.waiting - previous_waiting) / elapsed
    recent_service = (previous_ready + obs.ready) * obs.capacity / 2
    arrivals_per_s = max(0.0, recent_service + queue_growth)

    # Pending workers contribute during part of the lead time, on average.
    available_per_s = (obs.ready + obs.starting / 2) * obs.capacity
    backlog_at_ready = max(0.0, obs.waiting + (arrivals_per_s - available_per_s) * obs.cold_s)
    drain_window = max(DECIDE_EVERY, obs.cold_s)
    desired = math.ceil((arrivals_per_s + backlog_at_ready / drain_window) / obs.capacity)
    return min(MAX_WORKERS, max(MIN_WORKERS, current, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
