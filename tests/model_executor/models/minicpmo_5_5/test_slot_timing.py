# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-slot Stage 0 timing from synthetic step traces."""

from collections import defaultdict
from functools import partial
from itertools import count
from types import SimpleNamespace

import pytest

from vllm_omni.engine.duplex.session.perf_ledger import StageStepTrace
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.slot_timing import SlotTimer, SlotTiming
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.units import parse_unit

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

LISTEN, SPEAK, CHUNK_EOS, SPOKEN_END, TOOL_START, STOP, BUDGET, NO_ACTION = range(1, 9)
SPEECH, CALL = 20, 30
PROTOCOL = SimpleNamespace(
    stop=STOP,
    listen=LISTEN,
    speak=SPEAK,
    controls=frozenset(range(1, 9)),
    parse_unit=partial(
        parse_unit, spoken_end=SPOKEN_END, stop=STOP, listen=LISTEN, spoken_boundaries={LISTEN, CHUNK_EOS}
    ),
)


class _Timer(SlotTimer):
    """Number the records of each stage as the runner does. Stage 0 records in ``lost`` never arrive."""

    def __init__(self, out, lost=()):
        super().__init__(PROTOCOL, out.append)
        self._numbers: defaultdict[int, count[int]] = defaultdict(count)
        self._lost = lost
        self.offered: dict[int, int] = {}

    def step(self, tokens, *spans, stage_id=0, session_id="s"):
        record_seq = self.offered[stage_id] = next(self._numbers[stage_id])
        if stage_id != 0 or record_seq not in self._lost:
            self.add(StageStepTrace(session_id, stage_id, record_seq, tokens, spans))


def _feed(timer, ids, *, chunk=(0, 1), session_id="s", first=100, step=10, gaps=None, start=0):
    for index, token in enumerate(ids):
        start += (gaps or {}).get(index, 0)
        duration = first if index == 0 else step
        timer.step((token,), (*chunk, start, duration), session_id=session_id)
        start += duration
    return start


def _one(ids, **kwargs):
    out: list[SlotTiming] = []
    timer = _Timer(out)
    end = _feed(timer, ids, **kwargs)
    (timing,) = out
    assert timing.total_ns == end
    return timing


@pytest.mark.parametrize(
    "ids, listens, phases, counts",
    [
        pytest.param(
            [SPEAK, SPEECH, SPEECH, CHUNK_EOS, SPOKEN_END, TOOL_START, CALL, CALL, CALL, NO_ACTION, STOP],
            (False, False),
            (100, 40, 60),
            (2, 3, 6),
            id="speak-and-call",
        ),
        pytest.param(
            [SPEAK, SPEECH, CHUNK_EOS, SPOKEN_END, TOOL_START, NO_ACTION, STOP],
            (False, False),
            (100, 30, 30),
            (1, 0, 6),
            id="speak-only",
        ),
        pytest.param(
            [LISTEN, SPOKEN_END, TOOL_START, CALL, CALL, NO_ACTION, STOP],
            (True, False),
            (100, 10, 50),
            (0, 2, 5),
            id="listen-and-call",
        ),
        pytest.param(
            [LISTEN, SPOKEN_END, TOOL_START, *[CALL] * 45, BUDGET, STOP],
            (True, False),
            (100, 10, 480),
            (0, 45, 5),
            id="listen-budget",
        ),
        pytest.param(
            [SPEAK, CHUNK_EOS, SPOKEN_END, TOOL_START, *[CALL] * 25, BUDGET, STOP],
            (False, True),
            (100, 20, 280),
            (0, 25, 6),
            id="empty-speak-budget",
        ),
    ],
)
def test_each_slot_gets_its_own_steps(ids, listens, phases, counts):
    timing = _one(ids)
    assert (timing.model_listen, timing.empty_spoken) == listens
    assert timing.effective_listen is any(listens)
    assert (timing.first_token_ns, timing.spoken_ns, timing.non_spoken_ns) == phases
    assert (timing.spoken_tokens, timing.non_spoken_tokens, timing.control_tokens) == counts
    assert timing.idle_ns == 0


def test_waiting_between_steps_is_not_charged_to_a_slot():
    timing = _one([SPEAK, SPEECH, CHUNK_EOS, SPOKEN_END, TOOL_START, CALL, NO_ACTION, STOP], gaps={2: 7, 5: 30})
    assert (timing.first_token_ns, timing.spoken_ns, timing.non_spoken_ns, timing.idle_ns) == (100, 30, 40, 37)


def test_a_slow_step_counts_where_it_happened():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    start = 0
    for token, duration in [(LISTEN, 50), (SPOKEN_END, 5), (TOOL_START, 5), (CALL, 400), (NO_ACTION, 5), (STOP, 5)]:
        timer.step((token,), (0, 1, start, duration))
        start += duration
    assert (out[0].spoken_ns, out[0].non_spoken_ns) == (5, 415)


def test_input_work_before_the_first_token_belongs_to_the_first_phase():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    timer.step((LISTEN,), (0, 1, 0, 30), (0, 1, 40, 60))
    _feed(timer, [SPOKEN_END, TOOL_START, NO_ACTION, STOP], first=10, start=100)
    assert (out[0].first_token_ns, out[0].idle_ns, out[0].total_ns) == (90, 10, 140)


def test_a_cancelled_unit_is_counted_and_does_not_leak_into_the_next():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    _feed(timer, [SPEAK, SPEECH, SPEECH], chunk=(0, 2))
    _feed(timer, [LISTEN, SPOKEN_END, TOOL_START, NO_ACTION, STOP], chunk=(1, 1), start=500)
    assert timer.incomplete_units == 1
    assert [(t.perf_chunk, t.spoken_tokens, t.total_ns) for t in out] == [((1, 1), 0, 140)]


def test_a_unit_cut_off_by_the_end_of_the_session_is_counted_once():
    timer = _Timer([])
    _feed(timer, [SPEAK, SPEECH])
    timer.close()
    timer.close()
    assert timer.incomplete_units == 1


def test_a_record_without_tokens_after_a_finished_unit_is_not_an_incomplete_unit():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    end = _feed(timer, [LISTEN, SPOKEN_END, TOOL_START, NO_ACTION, STOP])
    timer.step((), (0, 1, end, 5))
    _feed(timer, [LISTEN, SPOKEN_END, TOOL_START, NO_ACTION, STOP], chunk=(0, 2), start=end + 5)
    assert (len(out), timer.incomplete_units) == (2, 0)


def test_a_unit_that_lost_its_decision_token_is_not_reported():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    _feed(timer, [SPEECH, SPEECH, CHUNK_EOS, SPOKEN_END, TOOL_START, NO_ACTION, STOP])
    assert (out, timer.incomplete_units) == ([], 1)


def test_time_from_another_chunk_is_reported_as_unassigned():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    timer.step((LISTEN,), (0, 1, 0, 30), (0, 2, 30, 20))
    _feed(timer, [SPOKEN_END, TOOL_START, NO_ACTION, STOP], chunk=(0, 2), first=10, start=50)
    assert (out[0].first_token_ns, timer.unassigned_ns) == (20, 30)


def test_steps_in_flight_together_are_not_counted_twice():
    """With async scheduling a step starts before the last one ends, and one more follows the stop token."""
    out: list[SlotTiming] = []
    timer = _Timer(out)
    timer.step((LISTEN,), (0, 1, 0, 33))
    for index, token in enumerate([SPOKEN_END, TOOL_START, CALL, NO_ACTION, STOP]):
        timer.step((token,), (0, 1, 17 + index * 13, 27))
    timer.step((LISTEN,), (0, 1, 82, 27), (0, 2, 1000, 33))
    (timing,) = out
    assert (timing.first_token_ns, timing.spoken_ns, timing.non_spoken_ns, timing.idle_ns) == (33, 11, 52, 0)
    assert (timing.total_ns, timer.unassigned_ns) == (96, 27)


def test_interleaved_sessions_and_other_stages_stay_separate():
    out: list[SlotTiming] = []
    timers = {name: _Timer(out) for name in "ab"}
    units = {"a": [LISTEN, SPOKEN_END, TOOL_START, CALL, NO_ACTION, STOP], "b": [SPEAK, SPEECH, CHUNK_EOS]}
    units["b"] += [SPOKEN_END, TOOL_START, STOP]
    for index in range(6):
        for name, timer in timers.items():
            timer.step((units[name][index],), (0, 1, index * 10, 10), session_id=name)
            timer.step((SPEECH,), (0, 1, index * 10, 999), stage_id=1, session_id=name)
    assert [(t.session_id, t.spoken_ns, t.non_spoken_ns) for t in out] == [("a", 10, 40), ("b", 30, 20)]


def test_a_step_that_crosses_slots_is_reported_instead_of_guessed():
    out: list[SlotTiming] = []
    timer = _Timer(out)
    for index, tokens in enumerate([(LISTEN,), (SPOKEN_END, TOOL_START), (NO_ACTION, STOP)]):
        timer.step(tokens, (0, 1, index * 10, 10))
    assert (out, timer.unsplit_units) == ([], 1)


@pytest.mark.parametrize("lost", range(11))
def test_a_unit_that_lost_any_record_is_left_out(lost):
    """If the end marker is lost, the next unit is left out too: its own first record may be missing as well."""
    ids = [SPEAK, SPEECH, SPEECH, CHUNK_EOS, SPOKEN_END, TOOL_START, CALL, CALL, CALL, NO_ACTION, STOP]
    out: list[SlotTiming] = []
    hit, other = _Timer(out, lost={lost}), _Timer(out)
    for seq in 1, 2, 3:
        _feed(hit, ids, chunk=(0, seq), session_id="hit")
        _feed(other, ids, chunk=(0, seq), session_id="other")
    rows = {name: [t.perf_chunk[1] for t in out if t.session_id == name] for name in ("hit", "other")}
    intact = [3] if lost == len(ids) - 1 else [2, 3]
    assert rows == {"hit": intact, "other": [1, 2, 3]}
    assert (hit.incomplete_units, other.incomplete_units) == (3 - len(intact), 0)
    assert (hit.lost_records, other.lost_records) == (1, 0)
    assert {(t.spoken_ns, t.idle_ns) for t in out} == {(40, 0)}


@pytest.mark.parametrize("first_lost", [6, 7, 11])
def test_records_lost_at_the_end_are_counted(first_lost):
    """They leave no gap. If the whole last unit is lost, only the last number offered shows it."""
    ids = [LISTEN, SPOKEN_END, TOOL_START, CALL, NO_ACTION, STOP]
    out: list[SlotTiming] = []
    hit, other = _Timer(out, lost=range(first_lost, 12)), _Timer(out)
    for name, timer in ("hit", hit), ("other", other):
        for seq in 1, 2:
            _feed(timer, ids, chunk=(0, seq), session_id=name)
            timer.step((SPEECH,), (0, seq, 0, 5), stage_id=1, session_id=name)
        for _ in range(2):
            timer.close(timer.offered[0])
    assert [(t.session_id, t.perf_chunk[1]) for t in out] == [("hit", 1), ("other", 1), ("other", 2)]
    assert (hit.incomplete_units, hit.lost_records) == (1, 12 - first_lost)
    assert (other.incomplete_units, other.lost_records) == (0, 0)
