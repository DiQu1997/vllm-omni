# Profiling

> **Warning:** Profiling is for development and debugging only. It adds significant overhead and should not be enabled in production.

## Offline multimodal and speech examples

Qwen2.5-Omni, Qwen3-Omni, MiniCPM-o and CosyVoice3 accept `--profiler-config`
as a JSON object and forward the parsed dictionary to `Omni`. Profiling is
disabled by default. The Qwen and MiniCPM-o examples also accept
`--enable-profiler` when the deploy config already defines a profiler. Invalid JSON and non-object
values such as `[]` or `null` are rejected by the argument parser before engine
initialization. Backend-specific fields are validated by the engine configuration.

```bash
python examples/offline_inference/qwen2_5_omni/end2end.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./perf/qwen2_5"}'

python examples/offline_inference/text_to_speech/cosyvoice3/end2end.py \
  --model /path/to/Fun-CosyVoice3-0.5B \
  --tokenizer /path/to/CosyVoice-BlankEN \
  --ref-audio /path/to/reference.wav \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./perf/cosyvoice3"}'
```

The scripts start profiling before generation and stop it after the requested
outputs have been processed. Qwen2.5-Omni defaults to stage 0. Qwen3-Omni,
MiniCPM-o and CosyVoice3 use the engine's default stage selection. For
Nsight Systems, use `{"profiler":"cuda"}`
and launch the example under `nsys profile` as described below.

### Shared argument-parser API

Example authors can reuse
[`add_profiler_config_arg`][vllm_omni.utils.profiler.add_profiler_config_arg]:

```python
import argparse

from vllm_omni.utils.profiler import add_profiler_config_arg

parser = argparse.ArgumentParser()
add_profiler_config_arg(parser)
args = parser.parse_args()
# Forward args.profiler_config to Omni(profiler_config=...).
```

The option defaults to `None`. When provided, it uses
[`parse_profiler_config`][vllm_omni.utils.profiler.parse_profiler_config], which
raises `argparse.ArgumentTypeError` for malformed JSON or non-object values.
[`parse_json_object`][vllm_omni.utils.profiler.parse_json_object] provides the same
validation with a caller-supplied flag name. These helpers validate the JSON
object shape only; they do not replace the engine's profiler configuration.

## Diffusion profiling

Diffusion profiling supports two backends through `profiler_config`:

- `torch`: detailed CPU/CUDA traces, operator tables, and optional memory snapshots
- `cuda`: low-overhead CUDA range control for NVIDIA Nsight Systems (`nsys`)

## 1. Configure `profiler_config`

Use `profiler_config` to enable profiling for a diffusion model. For diffusion usage, pass it directly to `Omni(...)` or `vllm serve`.

Minimal torch-profiler config:

```yaml
profiler_config:
  profiler: torch
  torch_profiler_dir: ./perf
```

Supported fields:

| Field | Description |
| --- | --- |
| `profiler` | Profiler backend. Supported values: `torch`, `cuda`. Use `torch` for `trace.json`, Excel operator tables, and optional memory snapshots. Use `cuda` for Nsight Systems only. |
| `torch_profiler_dir` | Output directory for torch-profiler artifacts. Required when `profiler: torch`. |
| `torch_profiler_use_gzip` | Compress `trace_rank*.json` into `trace_rank*.json.gz`. |
| `torch_profiler_record_shapes` | Record input shapes and add a `by_shape` sheet to `ops_rank*.xlsx`. |
| `torch_profiler_with_stack` | Record call stacks, add a `by_stack` sheet to `ops_rank*.xlsx`, and export `stacks_cpu_rank*.txt` and `stacks_cuda_rank*.txt`. |
| `torch_profiler_with_memory` | Enable memory profiling and attempt to dump `memory_snapshot_rank*.pickle`. The pickle is only generated when the current backend supports memory history and snapshot APIs. |
| `torch_profiler_with_flops` | Enable FLOPs collection in `torch.profiler`. This does not add a separate output file. |
| `torch_profiler_dump_cuda_time_total` | Export an additional text summary `profiler_out_<rank>.txt` sorted by `self_cuda_time_total`. |
| `delay_iterations` | Number of worker iterations to skip before profiling starts. |
| `max_iterations` | Maximum number of worker iterations to capture before auto-stop. |
| `wait_iterations` | Torch-profiler wait iterations before warmup. |
| `warmup_iterations` | Torch-profiler warmup iterations. |
| `active_iterations` | Torch-profiler active iterations. |

For detailed explanations of the fields, please refer to upstream vLLM implementation [vllm/config/profiler.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/profiler.py)

### Minimal configurations by output

Only collect trace output:

```python
profiler_config = {
    "profiler": "torch",
    "torch_profiler_dir": "./perf",
}
```

Outputs:

- `trace_rank*.json`
- `ops_rank*.xlsx` with a `summary` sheet

Collect compressed trace output:

```python
profiler_config = {
    "profiler": "torch",
    "torch_profiler_dir": "./perf",
    "torch_profiler_use_gzip": True,
}
```

Outputs:

- `trace_rank*.json.gz`
- `ops_rank*.xlsx` with a `summary` sheet

Collect trace and full operator tables:

```python
profiler_config = {
    "profiler": "torch",
    "torch_profiler_dir": "./perf",
    "torch_profiler_record_shapes": True,
    "torch_profiler_with_stack": True,
}
```

Outputs:

- `trace_rank*.json`
- `ops_rank*.xlsx` with `summary`, `by_shape`, and `by_stack`
- `stacks_cpu_rank*.txt`
- `stacks_cuda_rank*.txt`

Collect trace, operator tables, and memory snapshots:

```python
profiler_config = {
    "profiler": "torch",
    "torch_profiler_dir": "./perf",
    "torch_profiler_record_shapes": True,
    "torch_profiler_with_stack": True,
    "torch_profiler_with_memory": True,
}
```

Outputs:

- `trace_rank*.json`
- `ops_rank*.xlsx` with `summary`, `by_shape`, and `by_stack`
- `stacks_cpu_rank*.txt`
- `stacks_cuda_rank*.txt`
- `memory_snapshot_rank*.pickle` when supported by the current backend

### Full torch-profiler configuration

If you want to enable the commonly used torch-profiler options together:

```python
profiler_config = {
    "profiler": "torch",
    "torch_profiler_dir": "./perf",
    "torch_profiler_use_gzip": False,
    "torch_profiler_record_shapes": True,
    "torch_profiler_with_stack": True,
    "torch_profiler_with_memory": True,
    "torch_profiler_with_flops": False,
    "torch_profiler_dump_cuda_time_total": False,
    "delay_iterations": 0,
    "max_iterations": 0,
    "wait_iterations": 0,
    "warmup_iterations": 0,
    "active_iterations": 1,
}
```

## 2. Profiling Diffusion with PyTorch Profiler

Single-stage diffusion models use `start_profile()` / `stop_profile()` controls. The profiler only writes artifacts after profiling has been started and then stopped.

```python
from vllm_omni import Omni

omni = Omni(
    model="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    profiler_config={
        "profiler": "torch",
        "torch_profiler_dir": "./perf",
    },
)

omni.start_profile()
...
omni.stop_profile()
```

For diffusion offline example scripts under `examples/offline_inference/`, pass `--profiler-config` as a JSON object. The script enables profiling when this argument is set and wraps generation with `start_profile()` / `stop_profile()`.

Example:

```bash
python examples/offline_inference/image_to_video/image_to_video.py \
  --model Wan-AI/Wan2.2-I2V-A14B-Diffusers \
  --image input.jpg \
  --prompt "A cat playing with yarn" \
  --profiler-config '{
    "profiler": "torch",
    "torch_profiler_dir": "./perf",
    "torch_profiler_record_shapes": true,
    "torch_profiler_with_stack": true
  }'
```

Examples:

1. [Image edit example](https://github.com/vllm-project/vllm-omni/blob/main/examples/offline_inference/image_to_image/image_edit.py)
2. [Image to video example](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/image_to_video)

## 3. Profiling Diffusion with Nsight Systems (`nsys`)

For Nsight Systems, use `profiler: cuda` and wrap the process with `nsys profile`.

```bash
nsys profile \
  --trace-fork-before-exec=true \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  --capture-range-end=repeat \
  -o diffusion_trace \
  python image_to_video.py ...
```

The Python process being profiled must create the diffusion engine with:

```python
profiler_config = {"profiler": "cuda"}
```

Then call `start_profile()` before the requests you want to capture and `stop_profile()` after them. The diffusion worker processes open and close the CUDA capture range themselves, so `nsys` sees the actual GPU work instead of only the parent process.

## 4. Profiling Online Serving

When `profiler_config.profiler` is set for a diffusion model, the server exposes:

- `POST /start_profile`
- `POST /stop_profile`

> **Note:** `VLLM_TORCH_PROFILER_DIR` was removed in vLLM v0.16.0 when profiling moved to `ProfilerConfig`. A stale value does not enable these endpoints. The server reads it only as a migration diagnostic: if it is set and no stage declares `profiler_config`, it logs a warning at startup and leaves `/start_profile` unregistered. Use `--profiler-config` as shown below, or a `profiler_config` block in the stage YAML. `--profiler-config` is a nested config flag, so it is listed under `vllm serve --help=all` or `vllm serve --help=VllmConfig` rather than in the default `--help` output.

### Start the server

Single-stage diffusion serving with torch profiler:

```bash
vllm serve Wan-AI/Wan2.2-I2V-A14B-Diffusers \
  --omni \
  --port 8091 \
  --profiler-config '{
    "profiler": "torch",
    "torch_profiler_dir": "/tmp/vllm_profile_wan22_i2v",
    "torch_profiler_with_stack": true,
    "torch_profiler_with_flops": false,
    "torch_profiler_use_gzip": true,
    "torch_profiler_dump_cuda_time_total": false,
    "torch_profiler_record_shapes": true,
    "torch_profiler_with_memory": true,
    "delay_iterations": 0,
    "max_iterations": 0,
    "wait_iterations": 0,
    "warmup_iterations": 0,
    "active_iterations": 1
  }'
```

Single-stage diffusion serving with Nsight Systems:

```bash
nsys profile \
  --trace-fork-before-exec=true \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  --capture-range-end=repeat \
  -o serving_trace \
  vllm serve Wan-AI/Wan2.2-I2V-A14B-Diffusers \
    --omni \
    --port 8091 \
    --profiler-config '{"profiler": "cuda"}'
```

### Control capture

Example profiling flow for an online Qwen-Image request:

```bash
# Start profiling.
curl -X POST http://localhost:8091/start_profile

# Send a Qwen-Image generation request while profiling is active.
curl http://localhost:8091/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen-Image",
    "prompt": "A red vintage bicycle parked beside a quiet canal at sunset"
  }'

# Stop profiling and flush profiler artifacts.
curl -X POST http://localhost:8091/stop_profile
```

## 5. Diffusion Pipeline Profiler

For lightweight per-stage pipeline timing such as `vae.decode` or `diffuse`, see [Diffusion Pipeline Profiler](model/adding_diffusion_model.md#diffusion-pipeline-profiler-performance-profiling). That utility logs stage durations only and does not generate torch-profiler artifacts such as `trace.json`, Excel tables, or memory snapshots.

## 6. Analyze Results

Torch-profiler output:

- Chrome/Perfetto trace: `trace_rank*.json` or `trace_rank*.json.gz`
- Excel workbook: `ops_rank*.xlsx` with `summary`, and optional `by_shape` / `by_stack` sheets
- Stack exports: `stacks_cpu_rank*.txt` and `stacks_cuda_rank*.txt` when stack capture is enabled
- Memory snapshot: `memory_snapshot_rank*.pickle` when memory capture is enabled and supported by the backend
- Optional CUDA-time text summary: `profiler_out_<rank>.txt` when `torch_profiler_dump_cuda_time_total` is enabled

CUDA profiler / Nsight Systems output:

- `.nsys-rep` report files written by `nsys -o ...`

Recommended viewers:

- [Perfetto](https://ui.perfetto.dev/) for torch traces
- `nsys stats <report>.nsys-rep` for CLI summaries
- Nsight Systems GUI for CUDA kernel timelines

For upstream background on the underlying vLLM profiling infrastructure, see the [vLLM profiling guide](https://docs.vllm.ai/en/stable/contributing/profiling/).

## 7. Profiling Omni AR/TTS stages

For Omni AR and TTS stages, put `profiler_config` under each stage that should
be captured. The serving API then controls a narrow window with
`POST /start_profile` and `POST /stop_profile`; model initialization and
warmup stay outside the trace.
Requests without a stage list target the stages with a configured profiler.
If a profiling RPC fails on a selected replica, the endpoint returns an HTTP
error after the stage calls finish.

Example stage override for a host-stack torch trace:

```bash
PROFILE='{"profiler":"torch","torch_profiler_dir":"/tmp/qwen3_tts_profile",'\
'"torch_profiler_with_stack":true,"torch_profiler_record_shapes":false,'\
'"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":true}'

vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni \
  --deploy-config vllm_omni/deploy/qwen3_tts_high_concurrency.yaml \
  --stage-overrides "{\"0\":{\"profiler_config\":$PROFILE},\"1\":{\"profiler_config\":$PROFILE}}"
```

After one or more warmup requests, capture one short measured request:

```bash
curl -sS -X POST http://127.0.0.1:8000/start_profile \
  -H 'Content-Type: application/json' -d '{"stages":[0,1]}'
# send one fixed /v1/audio/speech or /v1/chat/completions request here
curl -sS -X POST http://127.0.0.1:8000/stop_profile \
  -H 'Content-Type: application/json' -d '{"stages":[0,1]}'
```

For an Nsight Systems CUDA timeline, use the same stage override with
`{"profiler":"cuda"}` and wrap the server:

```bash
nsys profile --trace=cuda,nvtx,osrt --sample=process-tree \
  --cpuctxsw=process-tree --trace-fork-before-exec=true \
  --capture-range=cudaProfilerApi --capture-range-end=stop-shutdown \
  --cuda-graph-trace=node -o /tmp/qwen3_tts_nsys \
  vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni ...
```

For Omni AR workers, `profiler="cuda"` requires the native CUDA profiler
wrapper and uses `cudaProfilerStart/Stop`; the report is only valid if the
`/start_profile` and `/stop_profile` calls both succeed. Use `nsys stats` for
CUDA API, GPU kernel, OS runtime, and NVTX summaries. Treat profiler latency as
diagnostic only; use a separate no-profiler run for performance numbers.

## 8. Orchestrator Monitor

> **Warning:** Diagnostic only. Adds lightweight counters on the orchestrator poll loop and per-replica queue depth. Disable in production unless you are actively debugging orchestrator saturation.

Multi-stage omni pipelines route client-facing outputs and inter-stage connector traffic through a single-process orchestrator. When that loop is saturated (for example by large multimodal payloads on the poll path), TTFT and stability can degrade even when GPU stages are healthy. The orchestrator monitor records time-series signals to confirm whether the orchestrator or downstream stage queues are the bottleneck.

Enable on the stage-0 (orchestrator) process:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
  --stage-id 0 \
  --enable-orch-monitor
```

Optional output path override:

```bash
export VLLM_OMNI_ORCH_MONITOR_PATH=/tmp/vllm_omni_orch_monitor.json
```

If unset, the monitor writes `./vllm_omni_orch_monitor_<MMDDHHMM>.json` at shutdown.

### Recorded metrics

Each 1-second window records:

| Series | Description |
| --- | --- |
| `windows.duration_s` | Wall time covered by the window |
| `windows.loop_idle` / `windows.loop_active` | Orchestrator poll-loop iterations with no work vs. active forwarding |
| `windows.dispatch_queue_size` | Ready-queue size sampled at each monitor window boundary |
| `windows.dispatch_queue_high_water` | Maximum Event Driven ready-queue size observed in each window |
| `replicas.<stage,replica>.outputs_queue_size` | MP client `outputs_queue` backlog for that replica |
| `replicas.<stage,replica>.inflight` | Requests currently bound/routed to the replica |

On shutdown the server also logs a short summary (`loop_active_pct`, per-replica queue averages/maxima).

If a request also sets `return_stage_metrics=true`, each finished-stage snapshot
includes a bounded `orchestrator_snapshot` with current and run-high-water
dispatch depth plus per-replica output-queue and inflight values. This makes the
same signals available in serving benchmark result JSON without parsing the
shutdown file.

`loop_idle` and `loop_active` count loop iterations, so their absolute scale is
tied to which orchestration loop is running. Under the legacy poll loop
(`VLLM_OMNI_EVENT_DRIVEN_ORCH=0`) an idle orchestrator records roughly one
iteration per millisecond. Under the default event-driven loop (see
[Speech API](../serving/speech_api.md#orchestration-loop-experimental)) an idle
orchestrator wakes only once per 0.5 s reconcile timeout, while a busy one still
records one iteration per routed output. Window counts and the `loop_active_pct`
summary are therefore not comparable across the two modes.

For Event Driven runs, use `dispatch_queue_high_water` rather than only the
window-boundary `dispatch_queue_size`: a serial dispatcher can drain a burst
before the window closes, hiding a transient ready-queue backlog in the latter.

### Relationship to other diagnostics

This monitor is intentionally separate from the existing profiling tools:

| Tool | Scope | Output |
| --- | --- | --- |
| `--enable-diffusion-pipeline-profiler` | Diffusion stage functions (`vae.decode`, `diffuse`, …) | Per-request `stage_durations` / logs |
| `--enable-ar-profiler` | AR stage generation time | Per-request `stage_durations` |
| `profiler_config` (`torch` / `cuda`) | GPU/CPU kernels inside a stage worker | `trace.json`, Nsight, operator tables |
| Prometheus `/metrics` (`vllm:omni_*`) | Pipeline SLOs and cross-stage transfer | Continuous scrape endpoint |
| `--enable-orch-monitor` | Orchestrator poll loop + replica queue backlog | Single JSON file at shutdown |
| `vllm bench startup --omni` | Repeatable cold / warm wall-clock startup timing | CLI summary + optional benchmark JSON |
| `tools/profile_startup.py` (`py-spy` / `viztracer`) | Multi-process Python startup & shutdown bottlenecks | Annotated Perfetto trace + per-process summary |

The orchestrator monitor does not use `torch.profiler` because the bottleneck signal lives in the orchestrator process (poll-loop duty cycle and queue depth), not inside stage workers. It complements Prometheus metrics when you need a post-run time series for a benchmark or regression run.

Process liveness monitors (`monitor_engine_liveness`, worker/engine-core monitors) are unrelated: they detect crashed workers, not orchestrator load.

## 9. Profiling Startup and Shutdown

The request-scoped `start_profile` / `stop_profile` controls in Sections 1–7 intentionally exclude engine construction and teardown. To diagnose slow initialization or teardown across an entire Omni pipeline — both offline (`Omni(...)`) and online (`vllm serve --omni`) — profile the full process tree from outside the runtime.

### Why process-tree profiling is required

A single vLLM-Omni launch spans multiple Python processes and background threads:

- **Entrypoint / API process (`Omni`, `AsyncOmni`, or `APIServer`)**: resolves pipeline and deploy configs, checks or downloads model artifacts, runs the background `orchestrator` thread, and coordinates stage startup/shutdown. When `--api-server-count > 1`, multiple API worker processes attach to shared stage engines.
- **AR and Generation stage processes (`StageEngineCoreProc`)**: one subprocess per stage replica (and per local DP rank), responsible for model loading, `torch.compile` / Triton / FlashInfer warmup, KV cache allocation, and CUDA graph capture.
- **Diffusion stage and worker processes (`StageDiffusionProc` and `DiffusionWorker`)**: `StageDiffusionProc` runs `DiffusionEngine` in a child process and, under `MultiprocDiffusionExecutor`, spawns `DiffusionWorker` grandchildren that register `SIGKILL` as their parent-death signal.

Because stage workers normally launch via `spawn` (fresh interpreter imports in every child) and `DiffusionWorker` grandchildren may exit via `SIGKILL`, an external sampling profiler (`py-spy record --subprocesses`) is the recommended baseline across **all** stage types:

| Goal | Recommended tool | Notes |
| --- | --- | --- |
| Authoritative cold / warm wall-clock numbers | `vllm bench startup <model> --omni` | Never report benchmark latencies from a profiled run |
| Unified multi-process startup & shutdown timeline (CPU + waits) | `python tools/profile_startup.py record` (`py-spy --subprocesses`) | Zero runtime code changes; works across `spawn` and `fork`, AR/Generation/Diffusion, and `SIGKILL` worker teardown |
| Exact Python call counts and microsecond nesting | `viztracer --log_multiprocess` + `tools/profile_startup.py analyze` | Best for counting repeated `copy.deepcopy`, Pydantic validation, or config resolution calls; adds tracing overhead |
| Fast top-level import audit (no `ptrace` required) | `python -X importtime` | Identifies heavy eager module imports in a single process |
| Native CUDA initialization & compilation kernel timeline | `nsys profile --trace-fork-before-exec=true --sample=process-tree` | Complements Python traces when time is spent inside CUDA runtime or kernel compilation |

### Prerequisites and measurement discipline

Install `py-spy` (and optionally `viztracer`) in your development environment:

```bash
pip install py-spy viztracer
```

- **Linux / Docker `ptrace` permissions**: `py-spy` reads child process memory via `process_vm_readv` / `ptrace`. If `/proc/sys/kernel/yama/ptrace_scope` is `1`, run with `sudo -E`, temporarily set `sudo sysctl -w kernel.yama.ptrace_scope=0`, or add `--cap-add SYS_PTRACE` to `docker run`.
- **CPU-only vs. blocking waits (`--idle`)**: By default, `py-spy` samples only active CPU threads. Pass `--idle` whenever you suspect **blocking waits** (Hugging Face Hub HTTP requests, file locks, ZMQ startup handshakes, or serial stage shutdown waits); omit `--idle` when you want pure Python CPU hotspots to stand out.
- **Separate cold, warm, eager, and offline runs**:
    - Pin `VLLM_CACHE_ROOT` and `TORCHINDUCTOR_CACHE_DIR` to compare **cold** (empty directories) vs. **warm** (populated caches, verifying `OmniModelConfig.compile_factors()` cache hits).
    - Add `--enforce-eager` (or `enforce_eager=True`) in a separate run to strip out `torch.compile` and CUDA graph capture so avoidable Python overhead (imports, `deepcopy`, config validation) is immediately visible.
    - Compare default networking against `HF_HUB_OFFLINE=1` on an already-cached checkpoint to expose redundant Hugging Face Hub round trips.

### Profiling offline startup and shutdown (`Omni(...)`)

Use `tools/profile_startup.py record` to wrap any offline initialization script across AR/TTS or Diffusion models. The wrapper runs `py-spy record --subprocesses`, converts the multi-process samples into a single Perfetto Chrome Trace JSON with human-readable Omni stage track names, and prints a per-process bottleneck summary:

```bash
export VLLM_CACHE_ROOT=/tmp/omni_profile_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/omni_inductor_cache

python tools/profile_startup.py record \
  --idle \
  -o /tmp/omni_offline_startup.perfetto.json \
  --json-summary /tmp/omni_offline_summary.json \
  -- python -c '
from vllm_omni import Omni

omni = Omni(model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", enforce_eager=True)
omni.close()
'
```

The same command works unchanged for Diffusion pipelines (for example, replacing the model with a local tiny diffusion checkpoint or `Qwen/Qwen-Image`).

If you prefer to invoke `py-spy` directly (for example with `sudo` on a locked-down host), record Speedscope JSON and pass it to `analyze`:

```bash
sudo -E env PATH="$PATH" py-spy record \
  --subprocesses --rate 100 --idle \
  --format speedscope \
  -o /tmp/raw_startup.speedscope.json \
  -- python my_offline_init.py

python tools/profile_startup.py analyze \
  /tmp/raw_startup.speedscope.json \
  -o /tmp/omni_offline_startup.perfetto.json
```

### Profiling online serving startup and shutdown (`vllm serve --omni`)

When profiling `vllm serve --omni`, sending `SIGINT` (Ctrl-C) directly to `py-spy` detaches the sampler *before* the server tears down its stage workers. Instead, pass `--wait-health-url` to `tools/profile_startup.py record`: it polls `/health` until HTTP 200, logs the exact launch-to-ready time, and sends `SIGTERM` to the server child process while `py-spy` keeps recording the entire graceful shutdown across all stages:

```bash
python tools/profile_startup.py record \
  --idle \
  --wait-health-url http://127.0.0.1:8091/health \
  --post-ready-delay 1.0 \
  -o /tmp/omni_online_startup_shutdown.perfetto.json \
  --json-summary /tmp/omni_online_summary.json \
  -- vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
       --omni \
       --port 8091 \
       --enforce-eager
```

### Deep-diving call counts and imports (`viztracer` and `-X importtime`)

Sampling at 100 Hz can miss sub-millisecond functions called thousands of times. When a `py-spy` bucket points to Python config or object-copy overhead, run `viztracer` with depth and duration filters (unfiltered multi-process traces can grow to gigabytes and distort startup time):

```bash
viztracer \
  --log_multiprocess \
  --ignore_c_function \
  --min_duration 0.5ms \
  --max_stack_depth 25 \
  --tracer_entries 2000000 \
  -o /tmp/omni_viztracer.json \
  -- my_offline_init.py

# Annotate process names for Perfetto and print the per-process bucket summary:
python tools/profile_startup.py analyze \
  /tmp/omni_viztracer.json \
  -o /tmp/omni_viztracer.perfetto.json
```

> **Note:** `viztracer` flushes its ring buffer on normal exit or `SIGTERM`. Processes that terminate via `SIGKILL` (such as `DiffusionWorker` grandchildren when their parent exits abruptly) may be omitted from `viztracer` output; use `py-spy --subprocesses` whenever you need guaranteed coverage of every worker process during shutdown.

To audit eager top-level module imports without root or `ptrace` permissions:

```bash
python -X importtime -c "import vllm_omni.entrypoints.cli.serve" 2>&1 | tail -n 40
```

### Navigating multi-process traces in Perfetto

Open the generated `.perfetto.json` (or `.perfetto.json.gz`) in [Perfetto UI](https://ui.perfetto.dev/):

1. **Pin primary stage tracks**: `tools/profile_startup.py` labels and orders tracks from top to bottom as `[Frontend / Orchestrator] APIServer` (or `Omni MainProcess`), `[Stage N EngineCore] replica=M`, `[Diffusion Stage] StageDiffusionProc`, and `[Diffusion Worker] GPU WorkerProc`. Pin each process's `MainThread` and the parent's `orchestrator` thread.
2. **Ignore background polling threads**: Threads named `ResultPump`, ZMQ receiver/sender threads, heartbeat threads, and `tqdm` monitors spend nearly all of their lifetime in `ipc_idle_wait` (`poll` / `select`) when `--idle` is enabled.
3. **Check cross-process alignment**:
    - **Startup**: Look horizontally across stages. If `Stage 1` sits idle in `acquire_device_locks` or starts only after `Stage 0` finishes, initialization is serialized on shared-GPU locks (default when `parallel_stage_init` is disabled).
    - **Shutdown**: After `/health` becomes ready and `SIGTERM` is delivered, check whether `client.shutdown()` calls run sequentially across stages/replicas or block waiting on a specific worker's join timeout.
4. **Inspect avoidable Python bottleneck buckets**: `tools/profile_startup.py` classifies every sample stack into priority-ordered buckets (`shutdown`, `hf_hub`, `compile_jit`, `weight_load`, `config_validation`, `deepcopy`, `import`, `ipc_idle_wait`, `other`). High time in `hf_hub` on a warm cache indicates missing `local_files_only=True` fast paths; high `compile_jit` on a warm cache indicates unstable `compile_factors()`; high `deepcopy`, `config_validation`, or `import` indicates eager work or disabled features being initialized unconditionally.

You can also query any trace converted by `tools/profile_startup.py` (or recorded by `viztracer`) directly in the Perfetto UI **Query (SQL)** tab:

```sql
-- 1. Total traced slice duration per process and category bucket
SELECT
  p.name AS process_name,
  s.cat AS bucket,
  COUNT(*) AS slice_count,
  ROUND(SUM(s.dur) / 1e9, 3) AS cumulative_dur_s
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t ON tt.utid = t.utid
JOIN process p ON t.upid = p.upid
WHERE s.depth = 0
GROUP BY p.name, s.cat
ORDER BY cumulative_dur_s DESC;

-- 2. Longest startup/shutdown slices across all stage processes
SELECT
  p.name AS process_name,
  t.name AS thread_name,
  s.name AS frame,
  ROUND((s.ts - (SELECT MIN(ts) FROM slice)) / 1e9, 3) AS rel_start_s,
  ROUND(s.dur / 1e9, 3) AS dur_s
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t ON tt.utid = t.utid
JOIN process p ON t.upid = p.upid
WHERE s.dur > 100000000 -- > 100 ms (Perfetto slice.ts / slice.dur are in ns)
ORDER BY s.dur DESC
LIMIT 30;
```
