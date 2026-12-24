# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for tools/profile_startup.py."""

from __future__ import annotations

import io
import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from tools import profile_startup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_sample_speedscope() -> dict:
    return {
        "$schema": "https://www.speedscope.app/file-format-schema.json",
        "shared": {
            "frames": [
                {"name": "omni_run_server", "file": "/workspace/vllm_omni/entrypoints/openai/api_server.py", "line": 286},
                {"name": "omni_snapshot_download", "file": "/workspace/vllm_omni/entrypoints/omni_base.py", "line": 82},
                {"name": "poll", "file": "/usr/lib/python3.12/selectors.py", "line": 415},
                {"name": "deepcopy", "file": "/usr/lib/python3.12/copy.py", "line": 128},
                {"name": "run_stage_core", "file": "/workspace/vllm_omni/engine/stage_engine_core_proc.py", "line": 322},
                {"name": "compile_or_warm_up_model", "file": "/workspace/vllm/v1/worker/gpu_worker.py", "line": 210},
                {"name": "load_weights", "file": "/workspace/vllm_omni/model_executor/models/qwen.py", "line": 90},
                {"name": "run_diffusion_proc", "file": "/workspace/vllm_omni/diffusion/stage_diffusion_proc.py", "line": 748},
                {"name": "AutoConfig.from_pretrained", "file": "/site-packages/transformers/models/auto.py", "line": 50},
                {"name": "_worker_busy_loop", "file": "/workspace/vllm_omni/diffusion/worker/diffusion_worker.py", "line": 2609},
            ]
        },
        "profiles": [
            {
                "type": "sampled",
                "name": 'MainThread (pid 1001 - "VLLM::APIServer")',
                "unit": "seconds",
                "startValue": 0.0,
                "endValue": 0.4,
                # Includes two contiguous [0, 1, 2] samples, an empty idle gap [], and [0, 3]
                "samples": [[0, 1, 2], [0, 1, 2], [], [0, 3]],
                "weights": [0.1, 0.1, 0.1, 0.1],
            },
            {
                "type": "sampled",
                "name": 'MainThread (pid 1002 - "VLLM::StageEngineCoreProc_stage0_replica0_DP0")',
                "unit": "seconds",
                "startValue": 0.05,
                "endValue": 0.35,
                "samples": [[4, 6], [4, 5], [4, 5]],
                "weights": [0.1, 0.1, 0.1],
            },
            {
                "type": "sampled",
                "name": 'MainThread (pid 1003 - "StageDiffusionProc")',
                "unit": "seconds",
                "startValue": 0.1,
                "endValue": 0.2,
                "samples": [[7, 8]],
                "weights": [0.1],
            },
            {
                "type": "sampled",
                "name": 'MainThread (pid 1004 - "python -m multiprocessing.spawn")',
                "unit": "seconds",
                "startValue": 0.15,
                "endValue": 0.25,
                "samples": [[9]],
                "weights": [0.1],
            },
        ],
    }


def test_speedscope_role_inference_bucket_priority_and_perfetto_roundtrip(tmp_path: Path) -> None:
    speedscope_path = tmp_path / "sample.speedscope.json"
    speedscope_path.write_text(json.dumps(_make_sample_speedscope()), encoding="utf-8")

    analysis = profile_startup.load_and_analyze_trace(speedscope_path)
    assert analysis.source_format == "speedscope"
    assert set(analysis.processes) == {1001, 1002, 1003, 1004}

    api_proc = analysis.processes[1001]
    stage0_proc = analysis.processes[1002]
    diff_stage = analysis.processes[1003]
    diff_worker = analysis.processes[1004]

    assert api_proc.inferred_role == "[Frontend / Orchestrator] APIServer"
    assert stage0_proc.inferred_role == "[Stage 0 EngineCore] replica=0 dp=0"
    assert diff_stage.inferred_role == "[Diffusion Stage] StageDiffusionProc"
    # Inferred from diffusion_worker.py stack hint despite generic `multiprocessing.spawn` title.
    assert diff_worker.inferred_role == "[Diffusion Worker] GPU WorkerProc"
    assert api_proc.sort_index < stage0_proc.sort_index < diff_stage.sort_index < diff_worker.sort_index

    # `omni_snapshot_download -> selectors.poll` must be attributed to `hf_hub`, not `ipc_idle_wait`.
    assert api_proc.bucket_us["hf_hub"] == pytest.approx(200_000.0)
    assert api_proc.bucket_us["deepcopy"] == pytest.approx(100_000.0)
    assert api_proc.total_self_us == pytest.approx(300_000.0)

    assert stage0_proc.bucket_us["weight_load"] == pytest.approx(100_000.0)
    assert stage0_proc.bucket_us["compile_jit"] == pytest.approx(200_000.0)
    assert diff_stage.bucket_us["config_validation"] == pytest.approx(100_000.0)

    # Contiguous [0, 1, 2] samples (0.0..0.2s) merge into a single 200_000 us slice,
    # and the 0.1s empty gap shifts [0, 3] to ts=300_000 us.
    api_slices = [ev for ev in analysis.trace_events if ev.get("ph") == "X" and ev.get("pid") == 1001]
    deepcopy_slices = [ev for ev in api_slices if ev["name"].startswith("deepcopy")]
    assert len(deepcopy_slices) == 1
    assert deepcopy_slices[0]["ts"] == pytest.approx(300_000.0)
    assert deepcopy_slices[0]["dur"] == pytest.approx(100_000.0)

    # Gzipped Perfetto trace round-trips through Chrome Trace analyzer with identical self totals.
    gz_out = tmp_path / "annotated.perfetto.json.gz"
    profile_startup.write_perfetto_trace(analysis, gz_out)
    reloaded = profile_startup.load_and_analyze_trace(gz_out)
    assert reloaded.source_format == "chrometrace"
    for pid in (1001, 1002, 1003, 1004):
        assert reloaded.processes[pid].total_self_us == pytest.approx(analysis.processes[pid].total_self_us)


def test_chrometrace_nested_self_time_and_be_events(tmp_path: Path) -> None:
    events = [
        {"ph": "M", "pid": 200, "tid": 0, "name": "process_name", "args": {"name": "python"}},
        {"ph": "M", "pid": 200, "tid": 1, "name": "thread_name", "args": {"name": "orchestrator"}},
        # Parent span: 100 ms total; two children: 30 ms (config_validation) + 25 ms (shutdown via B/E) -> 45 ms self
        {"ph": "X", "pid": 200, "tid": 1, "ts": 0.0, "dur": 100_000.0, "name": "_bootstrap_orchestrator"},
        {"ph": "X", "pid": 200, "tid": 1, "ts": 10_000.0, "dur": 30_000.0, "name": "TypeAdapter.validate_python"},
        {"ph": "B", "pid": 200, "tid": 1, "ts": 60_000.0, "name": "StageRuntime.shutdown"},
        {"ph": "E", "pid": 200, "tid": 1, "ts": 85_000.0, "name": "StageRuntime.shutdown"},
    ]
    trace_path = tmp_path / "viz.json"
    trace_path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    analysis = profile_startup.load_and_analyze_trace(trace_path)
    proc = analysis.processes[200]
    assert proc.inferred_role == "[Entrypoint / Orchestrator] Omni MainProcess"
    assert proc.total_self_us == pytest.approx(100_000.0)
    assert proc.inclusive_us["_bootstrap_orchestrator"] == pytest.approx(100_000.0)
    assert proc.leaf_self_us["_bootstrap_orchestrator"] == pytest.approx(45_000.0)
    assert proc.bucket_us["config_validation"] == pytest.approx(30_000.0)
    assert proc.bucket_us["shutdown"] == pytest.approx(25_000.0)
    assert proc.bucket_us["other"] == pytest.approx(45_000.0)


def test_pyspy_raw_folded_format(tmp_path: Path) -> None:
    raw_path = tmp_path / "folded.txt"
    raw_path.write_text(
        'process 555:"VLLM::StageEngineCoreProc_stage1_replica2";MainThread;'
        "importlib._bootstrap._find_and_load;exec_module 4\n",
        encoding="utf-8",
    )
    analysis = profile_startup.load_and_analyze_trace(raw_path, sample_rate_hz=100.0)
    assert analysis.source_format == "pyspy_raw"
    proc = analysis.processes[555]
    assert proc.inferred_role == "[Stage 1 EngineCore] replica=2"
    assert proc.bucket_us["import"] == pytest.approx(40_000.0)

    report = profile_startup.format_summary_report(analysis, top_n=5)
    assert "[Stage 1 EngineCore] replica=2" in report
    assert "import (100%)" in report


def test_record_cli_waits_for_health_and_captures_graceful_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid_file = tmp_path / "server.pid"
    marker_file = tmp_path / "sigterm_received.txt"
    dummy_server = tmp_path / "dummy_server.py"
    dummy_server.write_text(
        textwrap.dedent(
            f"""\
            import os
            import signal
            import sys
            import time
            from pathlib import Path

            stop = False

            def _on_term(signum, frame):
                global stop
                Path({str(marker_file)!r}).write_text("graceful", encoding="utf-8")
                stop = True

            signal.signal(signal.SIGTERM, _on_term)
            Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
            deadline = time.monotonic() + 5.0
            while not stop and time.monotonic() < deadline:
                time.sleep(0.02)
            sys.exit(0)
            """
        ),
        encoding="utf-8",
    )

    fake_pyspy = tmp_path / "fake_pyspy.py"
    fake_pyspy.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import subprocess
            import sys

            argv = sys.argv[1:]
            out_idx = argv.index("-o") + 1
            out_path = argv[out_idx]
            sep = argv.index("--")
            target_cmd = argv[sep + 1 :]

            child = subprocess.Popen(target_cmd)
            rc = child.wait()
            trace = {{
                "shared": {{"frames": [{{"name": "omni_run_server", "file": "vllm_omni/entrypoints/openai/api_server.py", "line": 1}}]}},
                "profiles": [{{
                    "type": "sampled",
                    "name": f'MainThread (pid {{child.pid}} - "VLLM::APIServer")',
                    "unit": "seconds",
                    "startValue": 0.0,
                    "endValue": 0.02,
                    "samples": [[0], [0]],
                    "weights": [0.01, 0.01],
                }}],
            }}
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(trace, f)
            sys.exit(rc)
            """
        ),
        encoding="utf-8",
    )
    fake_pyspy.chmod(fake_pyspy.stat().st_mode | stat.S_IEXEC)

    class _FakeResp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    def _fake_urlopen(url: str, timeout: float = 1.0):
        if not pid_file.is_file():
            raise OSError("server not ready yet")
        return _FakeResp(b"ok")

    def _fake_children(parent_pid: int) -> list[int]:
        if pid_file.is_file():
            return [int(pid_file.read_text(encoding="utf-8").strip())]
        return []

    monkeypatch.setattr(profile_startup.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(profile_startup, "_find_direct_children_pids", _fake_children)

    perfetto_out = tmp_path / "online.perfetto.json"
    summary_out = tmp_path / "summary.json"
    rc = profile_startup.main(
        [
            "record",
            "--pyspy-bin",
            str(fake_pyspy),
            "--idle",
            "--wait-health-url",
            "http://127.0.0.1:8091/health",
            "--health-timeout",
            "5",
            "--post-ready-delay",
            "0.02",
            "-o",
            str(perfetto_out),
            "--json-summary",
            str(summary_out),
            "--",
            sys.executable,
            str(dummy_server),
        ]
    )
    assert rc == 0
    assert marker_file.read_text(encoding="utf-8") == "graceful"
    assert perfetto_out.is_file()
    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["ready_time_s"] is not None and summary["ready_time_s"] > 0
    assert summary["processes"][0]["role"] == "[Frontend / Orchestrator] APIServer"
