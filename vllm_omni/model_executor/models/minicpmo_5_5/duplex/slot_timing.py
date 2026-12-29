# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Split the measured Stage 0 steps of a tool unit into its two generation slots."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from vllm_omni.engine.duplex.session.perf_ledger import StageStepTrace

from .tools import ToolProtocol


@dataclass(frozen=True, slots=True)
class SlotTiming:
    """Where one unit's Stage 0 time went.

    The three ``*_ns`` phases follow generation order. ``first_token_ns`` runs up
    to the listen/speak decision and includes reading the unit's input,
    ``spoken_ns`` runs up to the spoken-slot end marker, and ``non_spoken_ns``
    covers the rest. Each counts engine steps only: ``idle_ns`` is the time
    between them. Token counts cover payload; markers are in ``control_tokens``.
    Tool-call tags and ``<|non_spoken_hold|>`` are model output that uses up the
    slot budget, so they count as payload.
    """

    session_id: str
    perf_chunk: tuple[int, int]
    model_listen: bool
    empty_spoken: bool
    first_token_ns: int
    spoken_ns: int
    non_spoken_ns: int
    idle_ns: int
    spoken_tokens: int
    non_spoken_tokens: int
    control_tokens: int

    @property
    def effective_listen(self) -> bool:
        return self.model_listen or self.empty_spoken

    @property
    def total_ns(self) -> int:
        return self.first_token_ns + self.spoken_ns + self.non_spoken_ns + self.idle_ns


class SlotTimer:
    """Consume one tool session's ``StageStepTrace`` records and emit a ``SlotTiming`` per finished unit.

    Units of a session without tools have no slots, so such a session needs no
    timer. Call ``close`` when the session ends. A bounded queue between the runner
    and the timer can lose records. ``lost_records`` counts them.

    ``incomplete_units`` counts units that emit nothing because their records are
    not a whole unit: cancelled ones, and those with a gap in ``record_seq``. A gap
    between two units also counts the later one, whose first record may be missing.
    A unit that lost all its records is never seen, so this is a lower bound if
    ``lost_records`` is not 0.
    ``unsplit_units`` counts units with a step that crossed a phase boundary, whose
    time therefore has no single phase. ``unassigned_ns`` is step time reported
    with a later chunk's output, which no unit includes.
    """

    def __init__(self, protocol: ToolProtocol, emit: Callable[[SlotTiming], None]) -> None:
        self._protocol = protocol
        self._emit = emit
        self._chunk: tuple[int, int] | None = None
        self._steps: list[tuple[tuple[int, ...], list[tuple[int, int]]]] = []
        self._next_record = 0
        self._has_gap = False
        self.lost_records = 0
        self.incomplete_units = 0
        self.unsplit_units = 0
        self.unassigned_ns = 0

    def add(self, step: StageStepTrace) -> None:
        if step.stage_id != 0:
            return
        chunk = step.spans[-1][:2]
        if chunk != self._chunk:
            self._leave_unit()
            self._chunk = chunk
        self._has_gap |= step.record_seq != self._next_record
        self.lost_records += max(0, step.record_seq - self._next_record)
        self._next_record = step.record_seq + 1
        spans = [(start, start + duration) for *row, start, duration in step.spans if tuple(row) == chunk]
        self.unassigned_ns += sum(duration for *row, _, duration in step.spans if tuple(row) != chunk)
        self._steps.append((step.token_ids, spans))
        if self._protocol.stop in step.token_ids:
            steps, self._steps = self._steps, []
            has_gap, self._has_gap = self._has_gap, False
            if has_gap:
                self.incomplete_units += 1
            else:
                self._finish(step.session_id, chunk, steps)

    def close(self, last_record: int | None = None) -> None:
        """Count the unit in progress, if it produced any token, as incomplete.

        Records lost at the end of the session leave no gap. If a queue feeds the
        timer, note each Stage 0 ``record_seq`` before the enqueue, drain the queue,
        and pass the last number here. Lost records then count as one more
        incomplete unit, even if no unit is in progress.
        """
        lost = 0 if last_record is None else max(0, last_record + 1 - self._next_record)
        self.lost_records += lost
        self._next_record += lost
        self._leave_unit(cut=lost > 0)

    def _leave_unit(self, cut: bool = False) -> None:
        self.incomplete_units += cut or any(tokens for tokens, _ in self._steps)
        self._chunk, self._steps, self._has_gap = None, [], False

    def _finish(self, session_id: str, chunk: tuple[int, int], steps) -> None:
        protocol = self._protocol
        ids = [token for tokens, _ in steps for token in tokens]
        unit = protocol.parse_unit(ids)
        if unit is None or unit.spoken.start != 0 or ids[0] not in (protocol.listen, protocol.speak):
            self.incomplete_units += 1
            return
        phase_ns = [0, 0, 0]
        idle_ns = position = 0
        pending_ns = 0
        previous_end: int | None = None
        for tokens, spans in steps:
            for start, end in sorted(spans):
                if previous_end is not None:
                    idle_ns += max(0, start - previous_end)
                    start = max(start, previous_end)
                pending_ns += max(0, end - start)
                previous_end = max(end, previous_end or end)
            if not tokens:
                continue
            phases = {
                0 if index == 0 else 1 if index <= unit.spoken.stop else 2
                for index in range(position, position + len(tokens))
            }
            if len(phases) > 1:
                self.unsplit_units += 1
                return
            phase_ns[phases.pop()] += pending_ns
            pending_ns = 0
            position += len(tokens)
        spoken = sum(token not in protocol.controls for token in ids[unit.spoken])
        non_spoken = sum(token not in protocol.controls for token in ids[unit.non_spoken])
        self._emit(
            SlotTiming(
                session_id=session_id,
                perf_chunk=chunk,
                model_listen=unit.model_listen,
                empty_spoken=unit.empty_spoken,
                first_token_ns=phase_ns[0],
                spoken_ns=phase_ns[1],
                non_spoken_ns=phase_ns[2],
                idle_ns=idle_ns,
                spoken_tokens=spoken,
                non_spoken_tokens=non_spoken,
                control_tokens=len(ids) - spoken - non_spoken,
            )
        )
