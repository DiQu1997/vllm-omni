from collections import Counter, defaultdict


def judge(t, sessions, traces, runners):
    """Leave out every chunk next to a gap and compare the kept ones with the server's own ledger."""
    verdict = Counter()
    opened = {r.session.session_id: r.session.perf.opened_at_ns for r in runners}
    streams = defaultdict(list)
    for row in traces["step"]:
        streams[row.session_id, row.stage_id].append(row)
    for session in sessions:
        name, ledger = session["session"], {}
        for turn in session["stats"]["turns"]:
            for chunk in turn["chunks"]:
                if chunk["truncated"] or turn["late_spans"]:
                    continue
                for work in chunk["stage_work"]:
                    ledger[work["stage_id"], turn["epoch"], chunk["seq"]] = [[s + opened[name], s + d + opened[name]] for s, d in work["spans"]]
        for stage in (0, 1, 2):
            spans, order, doubtful, expected = defaultdict(list), [], set(), 0
            for row in streams.get((name, stage), ()):
                chunks = [tuple(span[:2]) for span in row.spans]
                if row.record_seq != expected:
                    doubtful |= set(chunks) | set(order[-1:])
                expected = row.record_seq + 1
                for epoch, seq, start, duration in row.spans:
                    spans[epoch, seq].append((start, start + duration))
                    if (epoch, seq) not in order:
                        order.append((epoch, seq))
            doubtful |= set(order[-1:])
            for key, want in ledger.items():
                if key[0] != stage:
                    continue
                if key[1:] not in spans:
                    verdict["absent"] += 1
                    continue
                have = [s for s in t.union(spans[key[1:]]) if s[0] <= want[-1][1]]
                verdict[f"{'left_out' if key[1:] in doubtful else 'kept'}_{'right' if have == want else 'wrong'}"] += 1
    return dict(verdict)


async def main(omni, t, model):
    captured, original = [], t.check

    def check(*args):
        captured.append(args)
        return original(*args)

    t.check = check
    pool = t.clips(model, 20)
    for capacity, delay in ((8192, 0.0), (16, 0.05), (32, 0.035)):
        result, _ = await t.round_(omni, model, pool[:8], trace=True, path=f"/content/trace_gap_{capacity}.jsonl", capacity=capacity, write_delay_s=delay)
        print("GAPRULE", capacity, delay, {"receipts": result["receipts"], "steps": result["work_calls"], "refused": result["refused"], "errors": result["errors"]},
              judge(t, *captured[-1]), {k: result[k] for k in ("listen", "speak")}, flush=True)
