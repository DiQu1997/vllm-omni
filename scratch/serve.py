"""Load the engine once, then run every new /content/cmd/*.py (`async def main(omni, t, model)`) in this process."""
import asyncio, importlib, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))


async def serve(model, *deploy):
    import scratch.trace_check as t

    begin = time.monotonic()
    omni = t.load(model, *deploy, stage_init_timeout=1500, init_timeout=1800)
    print(f"READY after {time.monotonic() - begin:.0f} s", flush=True)
    commands, seen = Path("/content/cmd"), set()
    commands.mkdir(exist_ok=True)
    while True:
        for path in sorted(commands.glob("*.py")):
            if path.name in seen:
                continue
            seen.add(path.name)
            print(f"=== {path.name}", flush=True)
            try:
                importlib.reload(t)
                scope = {}
                exec(compile(path.read_text(), str(path), "exec"), scope)
                await scope["main"](omni, t, model)
                print(f"=== {path.name} done", flush=True)
            except Exception:
                traceback.print_exc()
                print(f"=== {path.name} failed", flush=True)
        await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(serve(*sys.argv[1:]))
