"""Check the duplex trace hooks of #13198, #13185 and #13241 on a real MiniCPM-o 4.5 (one GPU).

load() starts the engine once; run() can be repeated. Sessions stream recorded conversations in real time.
Each concurrency level alternates rounds with the hooks off and on, then one round uses a queue that is too small.
"""
import asyncio, hashlib, json, queue, statistics, subprocess, threading, time
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial
from pathlib import Path

RATE, CHUNK_MS = 16_000, 100


class Collector:
    """A bounded queue and a writer thread, as a benchmark collector would use."""

    def __init__(self, path, capacity=8192, write_delay_s=0.0):
        self.queue, self.rows, self.offer_ns = queue.Queue(capacity), [], defaultdict(list)
        self.write_delay_s = write_delay_s
        self.refused, self.runners, self.path, self.stop = Counter(), [], Path(path), threading.Event()
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def attach(self, runner):
        self.runners.append(runner)
        runner._unit_tracker.on_receipt_trace = partial(self.offer, "receipt")
        runner.model.on_append_mapping = partial(self.offer, "mapping")
        runner.on_stage_step = partial(self.offer, "step")

    def offer(self, kind, row):
        start = time.perf_counter_ns()
        try:
            self.queue.put_nowait((kind, row))
        except queue.Full:
            self.refused[kind] += 1
            raise
        finally:
            self.offer_ns[kind].append(time.perf_counter_ns() - start)

    def _write(self):
        with self.path.open("w") as out:
            while not (self.stop.is_set() and self.queue.empty()):
                try:
                    kind, row = self.queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                time.sleep(self.write_delay_s)
                self.rows.append((kind, row))
                out.write(json.dumps({"kind": kind, **asdict(row)}) + "\n")

    def close(self):
        self.stop.set()
        self.thread.join()
        by_kind = defaultdict(list)
        for kind, row in self.rows:
            by_kind[kind].append(row)
        return by_kind


class State:
    collector = None
    work_ns = []
    stats = True


def install():
    """Attach the collector when a runner is created, and time the call that hosts the step hook."""
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

    if getattr(DuplexSessionRunner, "_trace_check", False):
        return
    start, work = DuplexSessionRunner.start, DuplexSessionRunner.on_stage_work

    def traced_start(self):
        if State.collector is not None:
            State.collector.attach(self)
        return start(self)

    def timed_work(self, rows, *, token_ids=()):
        begin = time.perf_counter_ns()
        work(self, rows, token_ids=token_ids)
        State.work_ns.append(time.perf_counter_ns() - begin)

    DuplexSessionRunner.start, DuplexSessionRunner.on_stage_work = traced_start, timed_work
    DuplexSessionRunner._trace_check = True


def install_stats_switch():
    """Let a round open its sessions as if ``collect_stats`` were off."""
    from vllm_omni.engine.duplex.session.manager import DuplexSessionManager

    if getattr(DuplexSessionManager, "_trace_check", False):
        return
    ledger = DuplexSessionManager._session_perf_ledger
    DuplexSessionManager._session_perf_ledger = lambda self: ledger(self) if State.stats else None
    DuplexSessionManager._trace_check = True


def orchestrator_cpu_s():
    thread = next(t for t in threading.enumerate() if t.name == "orchestrator")
    return time.clock_gettime(time.pthread_getcpuclockid(thread.ident))


def load(model, deploy="minicpmo_4_5_trace_test.yaml", **kwargs):
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    install()
    config = Path(__file__).parents[1] / "vllm_omni/deploy" / deploy
    return DuplexOmni(model=model, trust_remote_code=True, deploy_config=str(config), **kwargs)


def clips(model, seconds=20):
    """Speech from the checkpoint's own sample files, then silence to leave room for the reply."""
    out = []
    for name in ("omni_duplex1.mp4", "Skiing.mp4", "audio_cases/minicpm_assistant__000_assistant_audio.wav", "bajie.wav", "nezha.wav", "sunwukong.wav"):
        command = ["ffmpeg", "-v", "error", "-i", str(Path(model) / "assets" / name), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
        pcm = subprocess.run(command, capture_output=True, check=True).stdout
        for offset in range(0, len(pcm) - 5 * RATE * 2, seconds * RATE * 2):
            out.append(pcm[offset : offset + seconds * RATE * 2] + bytes(6 * RATE * 2))
    return out


async def talk(omni, model, pcm, *, stats=True, cancel_after_s=None):
    from vllm_omni.clients.duplex import EventCollector, acknowledge_collected_playback
    from vllm_omni.clients.inline_duplex import InlineDuplexClient
    from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

    config = create_duplex_session_config(extra_body={"unit_receipts": True})
    client, events, sent, receipts = InlineDuplexClient(omni, model=model, config=config), EventCollector(), [], []
    first_audio = asyncio.Event()

    async def listen():
        async for event in client.events():
            events.add(event)
            if event.type == "response.output_audio.delta":
                first_audio.set()
            if event.type == "input_audio_buffer.unit_done":
                receipts.append((event.raw["audio_end_us"], event.raw["decision"], time.monotonic()))

    async def acknowledge():
        done = {}
        while True:
            await asyncio.sleep(0.25)
            await acknowledge_collected_playback(client, events, acknowledged_bytes=done)

    async def cancel():
        await first_audio.wait()
        await asyncio.sleep(cancel_after_s)
        await client.cancel_response()

    async with client:
        session_id = client.session_info["id"]
        tasks = [asyncio.create_task(listen()), asyncio.create_task(acknowledge())]
        if cancel_after_s is not None:
            tasks.append(asyncio.create_task(cancel()))
        step, begin = CHUNK_MS * RATE // 1000 * 2, time.monotonic()
        for offset in range(0, len(pcm), step):
            await client.append_audio(pcm[offset : offset + step])
            sent.append((min(offset + step, len(pcm)) // 2 * 1_000_000 // RATE, time.monotonic()))
            await asyncio.sleep(max(0.0, begin + (offset + step) / 2 / RATE - time.monotonic()))
        for _ in range(20):
            count = len(events.events)
            await asyncio.sleep(1.0)
            if len(events.events) == count:
                break
        stats = await client.get_session_stats() if stats else {}
        for task in tasks[1:]:
            task.cancel()
    tasks[0].cancel()
    latency = []
    for end_us, decision, received in receipts:
        latency.append((decision, (received - next(at for cumulative, at in sent if cumulative >= end_us)) * 1000))
    audio_s = sum(len(events.audio_bytes(r)) for r in events.response_ids) / 48_000
    return {"session": session_id, "receipts": [r[:2] for r in receipts], "latency": latency, "stats": stats,
            "errors": [e.get("error", e) for e in events.errors()], "reply_audio_s": round(audio_s, 1),
            "full_text": [events.response_text(r) for r in events.response_ids],
            "text": [events.response_text(r)[:60] for r in events.response_ids][:3]}


def union(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def check(sessions, traces, runners):
    """Join client receipts, trace rows and the server ledger; return counts of everything that does not agree."""
    result = Counter()
    receipts, mappings, steps = defaultdict(list), {}, defaultdict(list)
    for row in traces["receipt"]:
        receipts[row.session_id].append(row)
    for row in traces["mapping"]:
        result["duplicate_mappings"] += (row.session_id, row.unit_seq) in mappings
        mappings[row.session_id, row.unit_seq] = row
    for row in traces["step"]:
        steps[row.session_id, row.stage_id].append(row)
    issued = {runner.session.session_id: runner._stage_step_records for runner in runners}
    opened = {runner.session.session_id: runner.session.perf.opened_at_ns for runner in runners}
    per_unit = []
    for session in sessions:
        name = session["session"]
        result["client_receipts"] += len(session["receipts"])
        result["receipt_traces"] += len(receipts[name])
        result["receipt_time_mismatches"] += [r[0] for r in session["receipts"]] != [r.audio_end_us for r in receipts[name]]
        by_chunk = defaultdict(lambda: defaultdict(list))
        for (owner, stage), rows in steps.items():
            if owner != name:
                continue
            numbers = [row.record_seq for row in rows]
            result["steps"] += len(rows)
            result[f"steps_stage{stage}"] += len(rows)
            result["missing_step_records"] += numbers[-1] + 1 - len(numbers)
            result["lost_after_last_record"] += issued[name][stage] - numbers[-1] - 1
            result["out_of_order_steps"] += numbers != sorted(numbers)
            for row in rows:
                for epoch, seq, start, duration in row.spans:
                    by_chunk[epoch, seq][stage].append((start, start + duration))
        result["epochs"] = max([result["epochs"], *(row.spans[-1][0] for (owner, _), rows in steps.items() if owner == name for row in rows)])
        for row, (_, decision) in zip(receipts[name], session["receipts"]):
            mapping = mappings.get((name, row.unit_seq))
            if mapping is None or mapping.perf_chunk is None:
                result[f"receipts_without_chunk/{decision}"] += 1
                continue
            chunk = tuple(mapping.perf_chunk)
            spans = by_chunk[chunk].get(0)
            if not spans:
                result[f"receipts_without_stage0_steps/{decision}"] += 1
                continue
            result["receipts_joined_to_steps"] += 1
            rows = [r for r in steps[name, 0] if tuple(r.spans[-1][:2]) == chunk]
            per_unit.append((len(rows), sum(len(r.token_ids) for r in rows), sum(e - s for s, e in union(spans)) / 1e6))
        for turn in session["stats"].get("turns", ()):
            for chunk in turn["chunks"]:
                if chunk["truncated"] or turn["late_spans"]:
                    continue
                for work in chunk["stage_work"]:
                    ledger = [[s + opened[name], s + d + opened[name]] for s, d in work["spans"]]
                    end = ledger[-1][1]
                    ours = [s for s in union(by_chunk[turn["epoch"], chunk["seq"]][work["stage_id"]]) if s[0] <= end]
                    result["ledger_chunks_compared"] += 1
                    result["ledger_chunks_different"] += ours != ledger
    return dict(result), per_unit


def percentile(values, q):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 2) if values else None


async def round_(omni, model, pcms, *, trace, path=None, stats=True, cancel_after_s=None, **collector):
    install_stats_switch()
    State.collector, State.work_ns, State.stats = Collector(path, **collector) if trace else None, [], stats
    active, begin, cpu = State.collector, time.monotonic(), orchestrator_cpu_s()
    sessions = await asyncio.gather(*(talk(omni, model, pcm, stats=stats, cancel_after_s=cancel_after_s) for pcm in pcms))
    wall, cpu = time.monotonic() - begin, orchestrator_cpu_s() - cpu
    State.collector, State.stats = None, True
    out = {"n": len(pcms), "trace": trace, "stats": stats, "wall_s": round(wall, 1), "orchestrator_cpu_s": round(cpu, 3),
           "decisions": dict(Counter(r[1] for s in sessions for r in s["receipts"])),
           "text_hash": hashlib.sha256(json.dumps([s["full_text"] for s in sessions]).encode()).hexdigest()[:10], "errors": sum(len(s["errors"]) for s in sessions),
           "first_errors": [e for s in sessions for e in s["errors"]][:2], "reply_audio_s": [s["reply_audio_s"] for s in sessions],
           "receipts": sum(len(s["receipts"]) for s in sessions), "work_calls": len(State.work_ns),
           "work_us_p50": (percentile(State.work_ns, 0.5) or 0) / 1000, "work_us_p99": (percentile(State.work_ns, 0.99) or 0) / 1000,
           "work_ms_total": round(sum(State.work_ns) / 1e6, 2)}
    for decision in ("listen", "speak"):
        values = [ms for s in sessions for kind, ms in s["latency"] if kind == decision]
        out[decision] = {"units": len(values), "p50_ms": percentile(values, 0.5), "p95_ms": percentile(values, 0.95)}
    raw = {kind: [ms for s in sessions for k, ms in s["latency"] if k == kind] for kind in ("listen", "speak")}
    if trace:
        traces = active.close()
        out["join"], units = check(sessions, traces, active.runners)
        out["refused"] = dict(active.refused)
        out["hook_drops"] = {"step": sum(r.dropped_stage_steps for r in active.runners), "receipt": sum(r._unit_tracker.dropped_receipt_traces for r in active.runners), "mapping": sum(r.model.dropped_append_mappings for r in active.runners)}
        out["offer_us_p50"] = {k: round(statistics.median(v) / 1000, 2) for k, v in active.offer_ns.items()}
        if units:
            out["stage0_per_unit"] = {"steps_p50": percentile([u[0] for u in units], 0.5), "steps_max": max(u[0] for u in units), "tokens_p50": percentile([u[1] for u in units], 0.5), "busy_ms_p50": percentile([u[2] for u in units], 0.5), "busy_ms_p95": percentile([u[2] for u in units], 0.95)}
    out["texts"] = [t for s in sessions for t in s["text"]][:3]
    return out, raw


async def run(omni, model, levels=(1, 4, 8), repeats=2, out="/content/trace_results.json", seconds=20):
    pool, results, latencies = clips(model, seconds), [], defaultdict(list)
    print(f"{len(pool)} clips", flush=True)
    await round_(omni, model, pool[:2], trace=False)
    for n in levels:
        pcms = [pool[i % len(pool)] for i in range(n)]
        for repeat in range(repeats):
            for trace in (False, True) if repeat % 2 == 0 else (True, False):
                result, raw = await round_(omni, model, pcms, trace=trace, path=f"/content/trace_{n}_{repeat}.jsonl")
                results.append(result)
                for decision, values in raw.items():
                    latencies[f"{n}|{decision}|{'on' if trace else 'off'}"] += values
                print(json.dumps(result, ensure_ascii=False), flush=True)
    result, _ = await round_(omni, model, [pool[i % len(pool)] for i in range(levels[-1])], trace=True, path="/content/trace_slow.jsonl", capacity=64, write_delay_s=0.004)
    result["slow_writer"] = True
    results.append(result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    summary = {key: {"units": len(v), "p50_ms": percentile(v, 0.5), "p95_ms": percentile(v, 0.95)} for key, v in sorted(latencies.items())}
    Path(out).write_text(json.dumps({"rounds": results, "latency": summary}, ensure_ascii=False, indent=1))
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)
    return results, summary


async def compare(omni, model, levels=(1, 8), repeats=3, seconds=20):
    """Rotate three modes in one engine: nothing measured, stage times only, stage times plus all three hooks."""
    pool, modes = clips(model, seconds), {"off": (False, False), "stats": (False, True), "hooks": (True, True)}
    order, latencies, cpu = list(modes), defaultdict(list), defaultdict(list)
    for n in levels:
        pcms = [pool[i % len(pool)] for i in range(n)]
        for repeat in range(repeats):
            for mode in order[repeat % 3 :] + order[: repeat % 3]:
                trace, stats = modes[mode]
                result, raw = await round_(omni, model, pcms, trace=trace, stats=stats, path=f"/content/compare_{n}_{repeat}.jsonl")
                print(json.dumps({"mode": mode, **result}, ensure_ascii=False), flush=True)
                cpu[f"{n}|{mode}"].append(result["orchestrator_cpu_s"])
                for decision, values in raw.items():
                    latencies[f"{n}|{decision}|{mode}"] += values
    summary = {key: {"units": len(v), "p50_ms": percentile(v, 0.5), "p95_ms": percentile(v, 0.95)} for key, v in sorted(latencies.items())}
    print("COMPARE", json.dumps({"latency": summary, "orchestrator_cpu_s": cpu}, indent=1), flush=True)


async def cancelled(omni, model, n=4, seconds=20):
    """Cancel each reply shortly after it starts, while the user audio goes on."""
    pool = clips(model, seconds)
    result, _ = await round_(omni, model, pool[:n], trace=True, cancel_after_s=1.5, path="/content/trace_cancel.jsonl")
    print("CANCEL", json.dumps(result, ensure_ascii=False, indent=1), flush=True)
