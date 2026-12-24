#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Record, annotate, and summarize vLLM-Omni multi-process startup/shutdown traces.

This developer utility wraps ``py-spy record --subprocesses`` (without modifying
any ``vllm_omni`` runtime code) and post-processes traces from ``py-spy``
(Speedscope JSON, Chrome Trace JSON, or raw folded stacks) and ``viztracer``
(Chrome Trace JSON / ``.json.gz``):

1. Infers vLLM-Omni process roles (``APIServer/Orchestrator``,
   ``StageEngineCoreProc``, ``StageDiffusionProc``, ``DiffusionWorker``) from
   process titles, thread names, and call stacks, and injects Perfetto
   ``process_name`` / ``process_sort_index`` / ``thread_name`` metadata events
   so multi-process traces are readable in https://ui.perfetto.dev/.
2. Converts ``py-spy`` Speedscope or raw folded traces into multi-process
   Perfetto Chrome Trace JSON (``ph="X"`` complete slices) so all stage
   subprocesses can be inspected side-by-side on one shared timeline and queried
   with Perfetto SQL (``FROM slice``).
3. Prints a per-process bottleneck bucket breakdown (``hf_hub``, ``compile_jit``,
   ``weight_load``, ``import``, ``deepcopy``, ``config_validation``,
   ``shutdown``, ``ipc_idle_wait``, ``other``) and top self-time functions.

Examples:
    # Record offline Omni init + close and emit Perfetto trace + summary
    python tools/profile_startup.py record -o /tmp/omni_offline.perfetto.json \\
        -- python my_offline_init.py

    # Record online `vllm serve --omni` from t=0 through /health ready + SIGTERM shutdown
    python tools/profile_startup.py record -o /tmp/omni_online.perfetto.json \\
        --idle --wait-health-url http://127.0.0.1:8091/health \\
        -- vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --omni --port 8091

    # Annotate & summarize an existing Speedscope, Chrome Trace, VizTracer, or raw file
    python tools/profile_startup.py analyze /tmp/raw_or_speedscope.json \\
        -o /tmp/annotated.perfetto.json --top 15
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Priority-ordered startup/shutdown bottleneck buckets. Earlier buckets win when
# an outer frame calls into an inner helper (e.g. huggingface_hub -> urllib3 ->
# socket.recv is attributed to `hf_hub`, not `ipc_idle_wait`).
BUCKET_ORDER: tuple[str, ...] = (
    "shutdown",
    "hf_hub",
    "compile_jit",
    "weight_load",
    "config_validation",
    "deepcopy",
    "import",
    "ipc_idle_wait",
    "other",
)

_BUCKET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "shutdown",
        re.compile(
            r"(?:\bshutdown\b|\b_shutdown_base\b|\bweak_shutdown|\brelease_pools\b"
            r"|\bStageDiffusionProc\.close\b|\bDiffusionEngine\.close\b|\bOmniBase\.close\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "hf_hub",
        re.compile(
            r"(?:huggingface_hub|snapshot_download|hf_hub_download|file_or_path_exists"
            r"|try_to_load_from_cache|omni_snapshot_download|model_info|list_repo_files"
            r"|resolve_revision)",
            re.IGNORECASE,
        ),
    ),
    (
        "compile_jit",
        re.compile(
            r"(?:torch[./]_inductor|torch[./]_dynamo|\btriton\b|\bflashinfer\b"
            r"|compile_or_warm_up_model|regionally_compile|capture_model|cudagraph"
            r"|CUDA graph|compile_factors)",
            re.IGNORECASE,
        ),
    ),
    (
        "weight_load",
        re.compile(
            r"(?:safetensors|\bload_weights\b|\bload_model\b|diffusers_loader"
            r"|weight_utils|hub_prefetch)",
            re.IGNORECASE,
        ),
    ),
    (
        "config_validation",
        re.compile(
            r"(?:\bpydantic\b|TypeAdapter|omegaconf|AutoConfig|PretrainedConfig"
            r"|resolve_omni_config|StageConfigFactory|_validate_omni_fields)",
            re.IGNORECASE,
        ),
    ),
    (
        "deepcopy",
        re.compile(r"(?:\bdeepcopy\b|_deepcopy_)", re.IGNORECASE),
    ),
    (
        "import",
        re.compile(
            r"(?:importlib\._bootstrap|_find_and_load|_load_unlocked|exec_module)",
            re.IGNORECASE,
        ),
    ),
    (
        "ipc_idle_wait",
        re.compile(
            r"(?:\bselect\.|\bselectors\.|\bepoll\b|\bkqueue\b|\bpoll\b|\bzmq\b"
            r"|wait_for_engine_startup|_wait_for_orchestrator_init|acquire_device_locks"
            r"|threading\.py.*\bwait\b|\bsleep\b|Lock\.acquire| SemLock)",
            re.IGNORECASE,
        ),
    ),
)

_SPEEDSCOPE_PID_RE = re.compile(
    r"^(?P<thread>.+?)\s*\(pid\s+(?P<pid>\d+)(?:\s*-\s*\"?(?P<cmd>[^\"]*)\"?)?\)\s*$"
)
_RAW_PROC_RE = re.compile(r"^(?:process\s+)?(?P<pid>\d+):\"?(?P<cmd>[^\";]+)\"?$")
_STAGE_PROC_RE = re.compile(r"StageEngineCoreProc_(?P<stage>stage\d+|noid)_replica(?P<rep>\d+)(?:_DP(?P<dp>\d+))?")

_UNIT_TO_US: dict[str, float] = {
    "seconds": 1_000_000.0,
    "milliseconds": 1_000.0,
    "microseconds": 1.0,
    "nanoseconds": 0.001,
    "none": 10_000.0,  # Fallback: 100 Hz sample -> 10 ms
}


@dataclass
class ProcessStats:
    """Aggregated timing and inferred metadata for one traced OS process."""

    pid: int
    raw_name: str = ""
    inferred_role: str = ""
    sort_index: int = 900
    threads: dict[int, str] = field(default_factory=dict)
    total_self_us: float = 0.0
    bucket_us: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    leaf_self_us: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    inclusive_us: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    seen_hints: set[str] = field(default_factory=set)

    @property
    def display_name(self) -> str:
        role = self.inferred_role or self.raw_name or "PythonProcess"
        return f"{role} (pid={self.pid})"


@dataclass
class TraceAnalysis:
    """Normalized Perfetto events and per-process summary statistics."""

    trace_events: list[dict[str, Any]]
    processes: dict[int, ProcessStats]
    source_format: str
    wall_time_s: float | None = None
    ready_time_s: float | None = None

    def to_summary_dict(self, top_n: int = 10) -> dict[str, Any]:
        ordered = sorted(
            self.processes.values(),
            key=lambda p: (p.sort_index, -p.total_self_us, p.pid),
        )
        proc_entries: list[dict[str, Any]] = []
        for proc in ordered:
            total_s = proc.total_self_us / 1_000_000.0
            buckets = {
                b: round(proc.bucket_us.get(b, 0.0) / 1_000_000.0, 4)
                for b in BUCKET_ORDER
                if proc.bucket_us.get(b, 0.0) > 0
            }
            top_self = [
                {"frame": frame, "self_s": round(us / 1_000_000.0, 4)}
                for frame, us in sorted(proc.leaf_self_us.items(), key=lambda kv: -kv[1])[:top_n]
            ]
            top_incl = [
                {"frame": frame, "inclusive_s": round(us / 1_000_000.0, 4)}
                for frame, us in sorted(proc.inclusive_us.items(), key=lambda kv: -kv[1])[:top_n]
            ]
            proc_entries.append(
                {
                    "pid": proc.pid,
                    "role": proc.inferred_role or proc.raw_name or "PythonProcess",
                    "raw_name": proc.raw_name,
                    "sampled_total_s": round(total_s, 4),
                    "buckets_s": buckets,
                    "top_self": top_self,
                    "top_inclusive": top_incl,
                }
            )
        return {
            "source_format": self.source_format,
            "wall_time_s": round(self.wall_time_s, 4) if self.wall_time_s is not None else None,
            "ready_time_s": round(self.ready_time_s, 4) if self.ready_time_s is not None else None,
            "processes": proc_entries,
        }


def classify_stack_bucket(frames: Sequence[str]) -> str:
    """Classify a root-to-leaf call stack into the highest-priority startup bucket."""
    joined = "\n".join(frames)
    for bucket, pattern in _BUCKET_PATTERNS:
        if pattern.search(joined):
            return bucket
    return "other"


def infer_omni_role(raw_name: str, thread_names: Iterable[str], hints: Iterable[str]) -> tuple[str, int]:
    """Infer a human-readable vLLM-Omni process label and Perfetto track sort order."""
    combined = " ".join([raw_name, *thread_names, *hints])

    stage_match = _STAGE_PROC_RE.search(combined)
    if stage_match:
        stage = stage_match.group("stage")
        rep = stage_match.group("rep")
        dp = stage_match.group("dp")
        stage_num = int(stage.removeprefix("stage")) if stage.startswith("stage") else 0
        dp_suffix = f" dp={dp}" if dp is not None else ""
        return (f"[Stage {stage_num} EngineCore] replica={rep}{dp_suffix}", 100 + stage_num * 10 + int(rep))

    if "run_stage_core" in combined or "StageEngineCoreProc" in combined or "stage_engine_core_proc.py" in combined:
        return ("[Stage EngineCore] StageEngineCoreProc", 150)

    if (
        "diffusion_worker.py" in combined
        or "_worker_busy_loop" in combined
        or re.search(r"\bDiffusionWorker\b", combined)
    ):
        return ("[Diffusion Worker] GPU WorkerProc", 350)

    if "StageDiffusionProc" in combined or "run_diffusion_proc" in combined or "stage_diffusion_proc.py" in combined:
        return ("[Diffusion Stage] StageDiffusionProc", 300)

    if "APIServer" in combined or "omni_run_server" in combined or "api_server.py" in combined:
        return ("[Frontend / Orchestrator] APIServer", 10)

    if (
        "_bootstrap_orchestrator" in combined
        or "OmniBase.__init__" in combined
        or "omni_base.py" in combined
        or "omni_engine_base.py" in combined
        or "orchestrator" in {t.lower() for t in thread_names}
    ):
        return ("[Entrypoint / Orchestrator] Omni MainProcess", 20)

    if "vllm bench startup" in combined or "benchmark/startup.py" in combined:
        return ("[Benchmark Driver] bench startup", 5)

    cleaned = raw_name.strip()
    if cleaned:
        short = cleaned if len(cleaned) <= 48 else f"{cleaned[:45]}..."
        return (short, 800)
    return ("PythonProcess", 900)


def _format_frame(name: str, file_path: str | None = None, line: int | None = None) -> str:
    if not file_path:
        return name
    base = os.path.basename(file_path)
    if "vllm_omni/" in file_path:
        base = "vllm_omni/" + file_path.split("vllm_omni/", 1)[1]
    elif "vllm/" in file_path:
        base = "vllm/" + file_path.split("vllm/", 1)[1]
    if line:
        return f"{name} ({base}:{line})"
    return f"{name} ({base})"


def _record_stack_sample(
    proc: ProcessStats,
    stack_labels: Sequence[str],
    weight_us: float,
) -> str:
    if weight_us <= 0 or not stack_labels:
        return "other"
    bucket = classify_stack_bucket(stack_labels)
    proc.total_self_us += weight_us
    proc.bucket_us[bucket] += weight_us
    proc.leaf_self_us[stack_labels[-1]] += weight_us
    for label in dict.fromkeys(stack_labels):
        proc.inclusive_us[label] += weight_us
    for label in stack_labels:
        if any(
            token in label
            for token in (
                "stage_engine_core_proc",
                "stage_diffusion_proc",
                "diffusion_worker",
                "api_server",
                "omni_base",
                "omni_engine_base",
                "benchmark/startup",
                "run_stage_core",
                "run_diffusion_proc",
                "_worker_busy_loop",
                "omni_run_server",
                "_bootstrap_orchestrator",
            )
        ):
            proc.seen_hints.add(label)
    return bucket


def _finalize_metadata_events(
    processes: dict[int, ProcessStats],
    existing_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rebuild clean Perfetto metadata (`ph="M"`) events with inferred Omni roles."""
    non_meta: list[dict[str, Any]] = []
    for ev in existing_events:
        if ev.get("ph") == "M" and ev.get("name") in {"process_name", "process_sort_index", "thread_name"}:
            pid = ev.get("pid")
            tid = ev.get("tid")
            args = ev.get("args") or {}
            if isinstance(pid, int):
                pstats = processes.setdefault(pid, ProcessStats(pid=pid))
                if ev.get("name") == "process_name" and isinstance(args.get("name"), str) and not pstats.raw_name:
                    pstats.raw_name = args["name"]
                elif (
                    ev.get("name") == "thread_name"
                    and isinstance(tid, int)
                    and isinstance(args.get("name"), str)
                    and tid not in pstats.threads
                ):
                    pstats.threads[tid] = args["name"]
            continue
        non_meta.append(ev)

    meta_events: list[dict[str, Any]] = []
    for pid, pstats in sorted(processes.items()):
        role, sort_idx = infer_omni_role(pstats.raw_name, pstats.threads.values(), pstats.seen_hints)
        pstats.inferred_role = role
        pstats.sort_index = sort_idx
        meta_events.append(
            {
                "ph": "M",
                "pid": pid,
                "tid": 0,
                "name": "process_name",
                "args": {"name": pstats.display_name},
            }
        )
        meta_events.append(
            {
                "ph": "M",
                "pid": pid,
                "tid": 0,
                "name": "process_sort_index",
                "args": {"sort_index": sort_idx},
            }
        )
        for tid, tname in sorted(pstats.threads.items()):
            meta_events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "name": "thread_name",
                    "args": {"name": tname},
                }
            )
    return meta_events + non_meta


def _analyze_speedscope(data: dict[str, Any]) -> TraceAnalysis:
    shared_frames = (data.get("shared") or {}).get("frames") or []
    frame_labels: list[str] = []
    frame_meta: list[dict[str, Any]] = []
    for raw in shared_frames:
        name = str(raw.get("name") or "<unknown>")
        fpath = raw.get("file")
        line = raw.get("line")
        frame_labels.append(_format_frame(name, fpath, line))
        meta: dict[str, Any] = {}
        if fpath:
            meta["file"] = fpath
        if line is not None:
            meta["line"] = line
        frame_meta.append(meta)

    processes: dict[int, ProcessStats] = {}
    slice_events: list[dict[str, Any]] = []

    for prof_idx, profile in enumerate(data.get("profiles") or []):
        if profile.get("type") != "sampled":
            continue
        prof_name = str(profile.get("name") or f"Thread-{prof_idx}")
        match = _SPEEDSCOPE_PID_RE.match(prof_name)
        if match:
            thread_name = match.group("thread").strip()
            pid = int(match.group("pid"))
            cmd = (match.group("cmd") or "").strip()
        else:
            thread_name = prof_name
            pid = 1
            cmd = ""
        tid = prof_idx + 1

        pstats = processes.setdefault(pid, ProcessStats(pid=pid))
        if cmd and not pstats.raw_name:
            pstats.raw_name = cmd
        pstats.threads[tid] = thread_name

        unit = str(profile.get("unit") or "seconds")
        scale = _UNIT_TO_US.get(unit, 1_000_000.0)
        cur_us = float(profile.get("startValue") or 0.0) * scale
        samples: list[list[int]] = profile.get("samples") or []
        weights: list[float] = profile.get("weights") or [1.0] * len(samples)

        # Merge contiguous identical stack prefixes into clean ph="X" slices.
        open_stack: list[tuple[int, float, str]] = []  # (frame_idx, start_us, bucket)
        thread_slices: list[tuple[float, float, int, dict[str, Any]]] = []

        for sample, raw_weight in zip(samples, weights):
            w_us = float(raw_weight) * scale
            if w_us <= 0:
                continue
            labels = [frame_labels[idx] for idx in sample if 0 <= idx < len(frame_labels)]
            bucket = _record_stack_sample(pstats, labels, w_us)

            lcp = 0
            max_lcp = min(len(open_stack), len(sample))
            while lcp < max_lcp and open_stack[lcp][0] == sample[lcp]:
                lcp += 1

            for depth in range(len(open_stack) - 1, lcp - 1, -1):
                f_idx, start_us, open_bucket = open_stack.pop()
                dur_us = cur_us - start_us
                if dur_us > 0 and 0 <= f_idx < len(frame_labels):
                    ev = {
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": round(start_us, 2),
                        "dur": round(dur_us, 2),
                        "name": frame_labels[f_idx],
                        "cat": open_bucket,
                    }
                    if frame_meta[f_idx]:
                        ev["args"] = frame_meta[f_idx]
                    thread_slices.append((start_us, dur_us, depth, ev))

            for f_idx in sample[lcp:]:
                open_stack.append((f_idx, cur_us, bucket))

            cur_us += w_us

        for depth in range(len(open_stack) - 1, -1, -1):
            f_idx, start_us, open_bucket = open_stack.pop()
            dur_us = cur_us - start_us
            if dur_us > 0 and 0 <= f_idx < len(frame_labels):
                ev = {
                    "ph": "X",
                    "pid": pid,
                    "tid": tid,
                    "ts": round(start_us, 2),
                    "dur": round(dur_us, 2),
                    "name": frame_labels[f_idx],
                    "cat": open_bucket,
                }
                if frame_meta[f_idx]:
                    ev["args"] = frame_meta[f_idx]
                thread_slices.append((start_us, dur_us, depth, ev))

        # Sort parent-before-child so Perfetto renders nested stacks cleanly.
        thread_slices.sort(key=lambda item: (item[0], -item[1], item[2]))
        slice_events.extend(ev for _, _, _, ev in thread_slices)

    all_events = _finalize_metadata_events(processes, slice_events)
    return TraceAnalysis(trace_events=all_events, processes=processes, source_format="speedscope")


def _analyze_chrometrace(events: list[dict[str, Any]]) -> TraceAnalysis:
    processes: dict[int, ProcessStats] = {}

    # Pre-scan metadata events for raw process and thread names.
    for ev in events:
        if ev.get("ph") != "M":
            continue
        pid = ev.get("pid")
        tid = ev.get("tid")
        args = ev.get("args") or {}
        if not isinstance(pid, int):
            continue
        pstats = processes.setdefault(pid, ProcessStats(pid=pid))
        if ev.get("name") == "process_name" and isinstance(args.get("name"), str):
            pstats.raw_name = args["name"]
        elif ev.get("name") == "thread_name" and isinstance(tid, int) and isinstance(args.get("name"), str):
            pstats.threads[tid] = args["name"]

    # Group complete ("X") and paired ("B"/"E") events per (pid, tid) to compute self time.
    by_thread: dict[tuple[int, int], list[tuple[float, float, str]]] = defaultdict(list)
    open_be: dict[tuple[int, int], list[tuple[str, float]]] = defaultdict(list)

    for ev in events:
        ph = ev.get("ph")
        pid = ev.get("pid")
        tid = ev.get("tid", 0)
        if not isinstance(pid, int) or not isinstance(tid, int):
            continue
        name = str(ev.get("name") or "<unnamed>")
        ts = float(ev.get("ts") or 0.0)
        if ph == "X":
            dur = float(ev.get("dur") or 0.0)
            if dur > 0:
                by_thread[(pid, tid)].append((ts, dur, name))
        elif ph == "B":
            open_be[(pid, tid)].append((name, ts))
        elif ph == "E" and open_be[(pid, tid)]:
            b_name, b_ts = open_be[(pid, tid)].pop()
            dur = ts - b_ts
            if dur > 0:
                by_thread[(pid, tid)].append((b_ts, dur, b_name))

    for (pid, tid), spans in by_thread.items():
        pstats = processes.setdefault(pid, ProcessStats(pid=pid))
        pstats.threads.setdefault(tid, f"Thread-{tid}")
        # Order outer spans before inner spans: (start asc, duration desc).
        spans.sort(key=lambda s: (s[0], -s[1]))

        # Stack entries: [end_ts, name, total_dur, child_dur_acc, ancestor_names]
        active: list[list[Any]] = []

        def _flush_frame(item: list[Any], proc: ProcessStats = pstats) -> None:
            _, s_name, s_dur, child_dur, stack_names = item
            self_us = max(0.0, float(s_dur) - float(child_dur))
            proc.inclusive_us[s_name] += float(s_dur)
            if self_us > 0:
                bucket = classify_stack_bucket(stack_names)
                proc.total_self_us += self_us
                proc.bucket_us[bucket] += self_us
                proc.leaf_self_us[s_name] += self_us
            if any(
                tok in s_name
                for tok in (
                    "stage_engine_core_proc",
                    "stage_diffusion_proc",
                    "diffusion_worker",
                    "api_server",
                    "omni_base",
                    "omni_engine_base",
                    "run_stage_core",
                    "run_diffusion_proc",
                    "_worker_busy_loop",
                    "omni_run_server",
                    "_bootstrap_orchestrator",
                )
            ):
                proc.seen_hints.add(s_name)

        for start_ts, dur, name in spans:
            while active and start_ts >= active[-1][0] - 1e-6:
                _flush_frame(active.pop())
            if active:
                active[-1][3] += dur
                ancestors = [*active[-1][4], name]
            else:
                ancestors = [name]
            active.append([start_ts + dur, name, dur, 0.0, ancestors])

        while active:
            _flush_frame(active.pop())

    annotated = _finalize_metadata_events(processes, events)
    return TraceAnalysis(trace_events=annotated, processes=processes, source_format="chrometrace")


def _analyze_pyspy_raw(text: str, sample_rate_hz: float = 100.0) -> TraceAnalysis:
    """Parse `py-spy record --format raw --subprocesses` folded stacks."""
    sample_us = 1_000_000.0 / max(sample_rate_hz, 1.0)
    processes: dict[int, ProcessStats] = {}
    per_thread_samples: dict[tuple[int, str], list[tuple[list[str], float]]] = defaultdict(list)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or " " not in line:
            continue
        stack_part, count_str = line.rsplit(" ", 1)
        try:
            count = float(count_str)
        except ValueError:
            continue
        if count <= 0:
            continue

        tokens = [tok.strip() for tok in stack_part.split(";") if tok.strip()]
        if not tokens:
            continue

        pid = 1
        cmd = ""
        thread_name = "MainThread"
        frame_start = 0

        proc_match = _RAW_PROC_RE.match(tokens[0])
        if proc_match:
            pid = int(proc_match.group("pid"))
            cmd = proc_match.group("cmd").strip()
            frame_start = 1
            if len(tokens) > 1 and ("Thread" in tokens[1] or "0x" in tokens[1] or tokens[1] == "orchestrator"):
                thread_name = tokens[1]
                frame_start = 2
        elif "Thread" in tokens[0] or "0x" in tokens[0]:
            thread_name = tokens[0]
            frame_start = 1

        frames = tokens[frame_start:] or tokens
        weight_us = count * sample_us
        pstats = processes.setdefault(pid, ProcessStats(pid=pid))
        if cmd and not pstats.raw_name:
            pstats.raw_name = cmd
        _record_stack_sample(pstats, frames, weight_us)
        per_thread_samples[(pid, thread_name)].append((frames, weight_us))

    slice_events: list[dict[str, Any]] = []
    for tid_idx, ((pid, thread_name), samples) in enumerate(sorted(per_thread_samples.items()), start=1):
        pstats = processes[pid]
        pstats.threads[tid_idx] = thread_name
        cur_us = 0.0
        for frames, w_us in samples:
            bucket = classify_stack_bucket(frames)
            for frame in frames:
                slice_events.append(
                    {
                        "ph": "X",
                        "pid": pid,
                        "tid": tid_idx,
                        "ts": round(cur_us, 2),
                        "dur": round(w_us, 2),
                        "name": frame,
                        "cat": bucket,
                    }
                )
            cur_us += w_us

    all_events = _finalize_metadata_events(processes, slice_events)
    return TraceAnalysis(trace_events=all_events, processes=processes, source_format="pyspy_raw")


def load_and_analyze_trace(path: Path, *, sample_rate_hz: float = 100.0) -> TraceAnalysis:
    """Auto-detect trace format (Speedscope, Chrome Trace / VizTracer, or py-spy raw) and analyze."""
    if path.suffix == ".gz" or path.name.endswith(".json.gz"):
        raw_text = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        raw_text = path.read_text(encoding="utf-8")

    stripped = raw_text.lstrip()
    if stripped.startswith(("{", "[")):
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return _analyze_chrometrace(parsed)
        if isinstance(parsed, dict):
            if "profiles" in parsed and "shared" in parsed:
                return _analyze_speedscope(parsed)
            if isinstance(parsed.get("traceEvents"), list):
                return _analyze_chrometrace(parsed["traceEvents"])
            raise ValueError(f"Unrecognized JSON trace schema in {path}")
    return _analyze_pyspy_raw(raw_text, sample_rate_hz=sample_rate_hz)


def write_perfetto_trace(analysis: TraceAnalysis, output_path: Path) -> None:
    """Write normalized Perfetto Chrome Trace JSON (supports `.gz` suffix)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"traceEvents": analysis.trace_events}, separators=(",", ":")).encode("utf-8")
    if output_path.suffix == ".gz":
        output_path.write_bytes(gzip.compress(payload))
    else:
        output_path.write_bytes(payload)


def format_summary_report(analysis: TraceAnalysis, *, top_n: int = 10) -> str:
    """Format a human-readable multi-process startup/shutdown report."""
    lines: list[str] = []
    lines.append("=" * 84)
    header = f"vLLM-Omni Startup / Shutdown Profile Summary (source: {analysis.source_format})"
    lines.append(header)
    if analysis.wall_time_s is not None or analysis.ready_time_s is not None:
        parts = []
        if analysis.ready_time_s is not None:
            parts.append(f"launch->ready: {analysis.ready_time_s:.2f}s")
        if analysis.wall_time_s is not None:
            parts.append(f"total wall: {analysis.wall_time_s:.2f}s")
        lines.append("Timing: " + " | ".join(parts))
    lines.append("=" * 84)

    ordered = sorted(
        analysis.processes.values(),
        key=lambda p: (p.sort_index, -p.total_self_us, p.pid),
    )
    if not ordered:
        lines.append("No sampled Python frames found in trace.")
        return "\n".join(lines)

    lines.append(f"{'PID':>7}  {'Sampled(s)':>10}  {'Dominant Bucket':<18}  Inferred Omni Role")
    lines.append(f"{'---':>7}  {'----------':>10}  {'---------------':<18}  ------------------")
    for proc in ordered:
        total_s = proc.total_self_us / 1_000_000.0
        dominant = max(BUCKET_ORDER, key=lambda b: proc.bucket_us.get(b, 0.0)) if proc.total_self_us > 0 else "-"
        dom_pct = (proc.bucket_us.get(dominant, 0.0) / proc.total_self_us * 100.0) if proc.total_self_us > 0 else 0.0
        dom_label = f"{dominant} ({dom_pct:.0f}%)" if proc.total_self_us > 0 else "-"
        role = proc.inferred_role or proc.raw_name or "PythonProcess"
        lines.append(f"{proc.pid:>7}  {total_s:>10.2f}  {dom_label:<18}  {role}")

    for proc in ordered:
        if proc.total_self_us <= 0:
            continue
        total_s = proc.total_self_us / 1_000_000.0
        lines.append("")
        lines.append(f"--- {proc.display_name} | sampled={total_s:.2f}s ---")
        bucket_parts = []
        for b in BUCKET_ORDER:
            b_us = proc.bucket_us.get(b, 0.0)
            if b_us <= 0:
                continue
            pct = b_us / proc.total_self_us * 100.0
            bucket_parts.append(f"{b}={b_us / 1_000_000.0:.2f}s ({pct:.1f}%)")
        lines.append("  Buckets: " + ", ".join(bucket_parts))
        lines.append(f"  Top {top_n} leaf functions (self time):")
        for frame, us in sorted(proc.leaf_self_us.items(), key=lambda kv: -kv[1])[:top_n]:
            pct = us / proc.total_self_us * 100.0
            lines.append(f"    {us / 1_000_000.0:>7.3f}s ({pct:>5.1f}%)  {frame}")

    lines.append("=" * 84)
    return "\n".join(lines)


def _find_direct_children_pids(parent_pid: int) -> list[int]:
    """Return direct child PIDs of ``parent_pid`` via Linux ``/proc`` or POSIX ``ps``."""
    proc_children = Path(f"/proc/{parent_pid}/task/{parent_pid}/children")
    if proc_children.is_file():
        try:
            raw = proc_children.read_text(encoding="utf-8").split()
            return [int(tok) for tok in raw if tok.isdigit()]
        except OSError:
            pass

    try:
        completed = subprocess.run(
            ["ps", "-eo", "pid=,ppid="],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    children: list[int] = []
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if ppid == parent_pid:
            children.append(pid)
    return children


def _poll_health_and_terminate(
    *,
    pyspy_proc: subprocess.Popen[Any],
    health_url: str,
    timeout_s: float,
    post_ready_delay_s: float,
    shutdown_timeout_s: float,
    start_ts: float,
    result_box: dict[str, Any],
) -> None:
    """Wait for ``health_url`` to return HTTP 200, then send SIGTERM to py-spy's target child."""
    deadline = start_ts + timeout_s
    while time.perf_counter() < deadline:
        if pyspy_proc.poll() is not None:
            return
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if 200 <= resp.status < 300:
                    result_box["ready_time_s"] = time.perf_counter() - start_ts
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    else:
        result_box["timed_out"] = True

    if pyspy_proc.poll() is not None:
        return
    if post_ready_delay_s > 0 and not result_box.get("timed_out"):
        time.sleep(post_ready_delay_s)

    # Signal the target child (NOT py-spy itself) so py-spy continues sampling
    # the entire graceful shutdown path until the server exits.
    targets = _find_direct_children_pids(pyspy_proc.pid)
    for child_pid in targets:
        try:
            os.kill(child_pid, signal.SIGTERM)
        except OSError:
            pass

    if shutdown_timeout_s > 0 and targets:
        kill_deadline = time.perf_counter() + shutdown_timeout_s
        while time.perf_counter() < kill_deadline:
            if pyspy_proc.poll() is not None:
                return
            time.sleep(0.25)
        for child_pid in _find_direct_children_pids(pyspy_proc.pid):
            try:
                os.kill(child_pid, signal.SIGKILL)
            except OSError:
                pass


def run_record(args: argparse.Namespace) -> int:
    """Run ``py-spy record --subprocesses``, convert to annotated Perfetto JSON, and print summary."""
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: missing target command after `--`.", file=sys.stderr)
        return 2

    pyspy_bin = shutil.which(args.pyspy_bin)
    if pyspy_bin is None:
        print(
            f"Error: `{args.pyspy_bin}` not found on PATH. Install with `pip install py-spy`.",
            file=sys.stderr,
        )
        return 2

    output_path = Path(args.output).resolve()
    with tempfile.TemporaryDirectory(prefix="vllm_omni_startup_prof_") as tmp_dir:
        raw_speedscope = Path(args.keep_speedscope).resolve() if args.keep_speedscope else Path(tmp_dir) / "raw.json"
        raw_speedscope.parent.mkdir(parents=True, exist_ok=True)

        # Always record Speedscope from py-spy: it is supported across py-spy 0.3.x
        # and 0.4.x, preserves per-PID thread names, and converts cleanly into
        # nested Perfetto `ph="X"` slices queryable via Perfetto SQL.
        pyspy_cmd = [
            pyspy_bin,
            "record",
            "--subprocesses",
            "--format",
            "speedscope",
            "--rate",
            str(args.rate),
            "-o",
            str(raw_speedscope),
        ]
        if args.idle:
            pyspy_cmd.append("--idle")
        if args.native:
            pyspy_cmd.append("--native")
        if args.nonblocking:
            pyspy_cmd.append("--nonblocking")
        pyspy_cmd.append("--")
        pyspy_cmd.extend(cmd)

        print(f"[profile_startup] Running: {' '.join(pyspy_cmd)}", file=sys.stderr)
        start_ts = time.perf_counter()
        proc = subprocess.Popen(pyspy_cmd)
        health_box: dict[str, Any] = {}
        watcher: threading.Thread | None = None
        if args.wait_health_url:
            watcher = threading.Thread(
                target=_poll_health_and_terminate,
                kwargs={
                    "pyspy_proc": proc,
                    "health_url": args.wait_health_url,
                    "timeout_s": float(args.health_timeout),
                    "post_ready_delay_s": float(args.post_ready_delay),
                    "shutdown_timeout_s": float(args.shutdown_timeout),
                    "start_ts": start_ts,
                    "result_box": health_box,
                },
                daemon=True,
            )
            watcher.start()

        returncode = proc.wait()
        wall_time_s = time.perf_counter() - start_ts
        if watcher is not None:
            watcher.join(timeout=2.0)

        if health_box.get("timed_out"):
            print(
                f"[profile_startup] Warning: health check {args.wait_health_url} timed out after "
                f"{args.health_timeout}s.",
                file=sys.stderr,
            )

        if not raw_speedscope.is_file():
            print(
                f"[profile_startup] Error: py-spy exited with code {returncode} without writing a trace. "
                "On Linux/Docker, check `/proc/sys/kernel/yama/ptrace_scope` or run with sudo / "
                "`--cap-add SYS_PTRACE`.",
                file=sys.stderr,
            )
            return returncode or 1

        analysis = load_and_analyze_trace(raw_speedscope, sample_rate_hz=float(args.rate))
        analysis.wall_time_s = wall_time_s
        analysis.ready_time_s = health_box.get("ready_time_s")
        write_perfetto_trace(analysis, output_path)

    print(format_summary_report(analysis, top_n=args.top))
    print(f"[profile_startup] Wrote annotated Perfetto trace to: {output_path}", file=sys.stderr)
    if args.json_summary:
        summary_path = Path(args.json_summary).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(analysis.to_summary_dict(top_n=args.top), indent=2) + "\n", encoding="utf-8")
        print(f"[profile_startup] Wrote JSON summary to: {summary_path}", file=sys.stderr)
    return 0


def run_analyze(args: argparse.Namespace) -> int:
    """Analyze an existing trace file, optionally writing an annotated Perfetto JSON."""
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        print(f"Error: input trace not found: {input_path}", file=sys.stderr)
        return 2

    analysis = load_and_analyze_trace(input_path, sample_rate_hz=float(args.rate))
    if args.output:
        out_path = Path(args.output).resolve()
        write_perfetto_trace(analysis, out_path)
        print(f"[profile_startup] Wrote annotated Perfetto trace to: {out_path}", file=sys.stderr)

    print(format_summary_report(analysis, top_n=args.top))
    if args.json_summary:
        summary_path = Path(args.json_summary).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(analysis.to_summary_dict(top_n=args.top), indent=2) + "\n", encoding="utf-8")
        print(f"[profile_startup] Wrote JSON summary to: {summary_path}", file=sys.stderr)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record, annotate, and summarize vLLM-Omni startup/shutdown traces for Perfetto."
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    rec = subparsers.add_parser(
        "record",
        help="Wrap a command with `py-spy record --subprocesses` and emit an annotated Perfetto trace.",
    )
    rec.add_argument("-o", "--output", required=True, help="Output Perfetto Chrome Trace path (.json or .json.gz).")
    rec.add_argument("--rate", type=int, default=100, help="Sampling rate in Hz for py-spy (default: 100).")
    rec.add_argument(
        "--idle",
        action="store_true",
        help="Include idle/sleeping frames (enable to catch lock, ZMQ handshake, and HF Hub network waits).",
    )
    rec.add_argument("--native", action="store_true", help="Include native C/C++/CUDA call frames when supported.")
    rec.add_argument("--nonblocking", action="store_true", help="Pass --nonblocking to py-spy.")
    rec.add_argument("--pyspy-bin", default="py-spy", help="Path or binary name for py-spy (default: py-spy).")
    rec.add_argument(
        "--keep-speedscope",
        default=None,
        help="Optional path to also retain the raw Speedscope JSON recorded by py-spy.",
    )
    rec.add_argument(
        "--wait-health-url",
        default=None,
        help="For online `vllm serve --omni`: poll this URL until HTTP 200, then send SIGTERM to capture shutdown.",
    )
    rec.add_argument(
        "--health-timeout",
        type=float,
        default=600.0,
        help="Timeout in seconds when waiting for --wait-health-url (default: 600).",
    )
    rec.add_argument(
        "--post-ready-delay",
        type=float,
        default=1.0,
        help="Seconds to pause after /health returns 200 before sending SIGTERM (default: 1.0).",
    )
    rec.add_argument(
        "--shutdown-timeout",
        type=float,
        default=120.0,
        help="Seconds to wait after SIGTERM before escalating to SIGKILL (default: 120).",
    )
    rec.add_argument("--top", type=int, default=10, help="Top-N leaf functions to display per process (default: 10).")
    rec.add_argument("--json-summary", default=None, help="Optional path to write machine-readable JSON summary.")
    rec.add_argument("command", nargs=argparse.REMAINDER, help="Command to profile, preceded by `--`.")

    ana = subparsers.add_parser(
        "analyze",
        help="Annotate and summarize an existing Speedscope, Chrome Trace / VizTracer, or py-spy raw trace.",
    )
    ana.add_argument("input", help="Input trace file (.json, .json.gz, or .txt).")
    ana.add_argument("-o", "--output", default=None, help="Optional output path for annotated Perfetto trace.")
    ana.add_argument("--rate", type=float, default=100.0, help="Sample rate Hz for raw folded traces (default: 100).")
    ana.add_argument("--top", type=int, default=10, help="Top-N leaf functions to display per process (default: 10).")
    ana.add_argument("--json-summary", default=None, help="Optional path to write machine-readable JSON summary.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "record":
        return run_record(args)
    if args.subcommand == "analyze":
        return run_analyze(args)
    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
