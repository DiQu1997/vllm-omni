"""Real-model check of duplex input resampling (#12344).

Each clip is sent three times in real time: already at 16 kHz (converted in one piece), the same again to see how
repeatable the replies are, and at 48 kHz in 1024-sample appends, which the server has to resample.
"""
import asyncio, json, subprocess, time
from pathlib import Path

import numpy as np

RATE, NAMES = 48_000, ("omni_duplex1.mp4", "Skiing.mp4", "audio_cases/minicpm_assistant__000_assistant_audio.wav", "bajie.wav", "nezha.wav", "sunwukong.wav")


def clips(model, seconds=20):
    out = []
    for name in NAMES:
        command = ["ffmpeg", "-v", "error", "-i", str(Path(model) / "assets" / name), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
        pcm = subprocess.run(command, capture_output=True, check=True).stdout
        for offset in range(0, len(pcm) - 5 * RATE * 2, seconds * RATE * 2):
            out.append(pcm[offset : offset + seconds * RATE * 2] + bytes(6 * RATE * 2))
    return out


def one_piece(pcm):
    """The clip at 16 kHz, converted once, behind the 10 samples of silence that the branch puts in front."""
    from vllm_omni.utils.audio_resample import StreamingAudioResampler

    samples = np.frombuffer(bytes(30 * 2) + pcm, dtype="<i2").astype(np.float32) / 32768
    output = StreamingAudioResampler(RATE, 16_000).process(samples, final=True)
    return np.clip(np.rint(output * 32768), -32768, 32767).astype("<i2").tobytes()


async def talk(omni, model, pcm, rate, samples):
    from vllm_omni.clients.duplex import AudioFormat, EventCollector, acknowledge_collected_playback
    from vllm_omni.clients.inline_duplex import InlineDuplexClient
    from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

    config = create_duplex_session_config(extra_body={"unit_receipts": True}, input_audio=AudioFormat("pcm16", rate))
    client, events, receipts = InlineDuplexClient(omni, model=model, config=config), EventCollector(), []

    async def listen():
        async for event in client.events():
            events.add(event)
            if event.type == "input_audio_buffer.unit_done":
                receipts.append((event.raw["audio_end_us"], event.raw["decision"]))

    async def acknowledge():
        done = {}
        while True:
            await asyncio.sleep(0.25)
            await acknowledge_collected_playback(client, events, acknowledged_bytes=done)

    async with client:
        tasks = [asyncio.create_task(listen()), asyncio.create_task(acknowledge())]
        step, begin = samples * 2, time.monotonic()
        for offset in range(0, len(pcm), step):
            await client.append_audio(pcm[offset : offset + step])
            await asyncio.sleep(max(0.0, begin + (offset + step) / 2 / rate - time.monotonic()))
        for _ in range(20):
            count = len(events.events)
            await asyncio.sleep(1.0)
            if len(events.events) == count:
                break
        tasks[1].cancel()
    tasks[0].cancel()
    return {"decisions": "".join({"listen": "L", "speak": "S"}.get(d, "?") for _, d in receipts), "last_end_us": receipts[-1][0] if receipts else None,
            "text": " | ".join(events.response_text(r) for r in events.response_ids), "errors": len(events.errors())}


async def run(omni, model, label):
    pool = clips(model)
    inputs = {"16k": ([one_piece(p) for p in pool], 16_000, 320), "16k again": ([one_piece(p) for p in pool], 16_000, 320), "48k": (pool, RATE, 1024)}
    await asyncio.gather(*(talk(omni, model, one_piece(p), 16_000, 320) for p in pool[:2]))
    results = {}
    for name, (pcms, rate, samples) in inputs.items():
        results[name] = await asyncio.gather(*(talk(omni, model, pcm, rate, samples) for pcm in pcms))
    reference = results["16k"]
    for name, rows in results.items():
        same = {key: sum(a[key] == b[key] for a, b in zip(rows, reference)) for key in ("decisions", "text")}
        print("RESAMPLE", label, name, {"clips": len(rows), "same_as_16k": same, "errors": sum(r["errors"] for r in rows)}, flush=True)
    for index in range(len(pool)):
        for name in results:
            row = results[name][index]
            print("  ", index, f"{name:9}", row["decisions"], row["last_end_us"], row["text"][:90], flush=True)
    Path(f"/content/resample_{label}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))


async def one_by_one(omni, model, label, indexes=(0, 1, 3, 5, 7)):
    """One session at a time: replies repeat exactly only when nothing else shares the batch."""
    pool, results = clips(model), {}
    await talk(omni, model, one_piece(pool[0]), 16_000, 320)
    for index in indexes:
        rows = results[index] = {"16k": await talk(omni, model, one_piece(pool[index]), 16_000, 320), "48k": await talk(omni, model, pool[index], RATE, 1024)}
        print("RESAMPLE", label, index, *(f"same_{key}={rows['16k'][key] == rows['48k'][key]}" for key in ("decisions", "text")), flush=True)
        for name, row in rows.items():
            print("  ", name, row["decisions"], row["last_end_us"], "errors", row["errors"], row["text"][:200], flush=True)
    Path(f"/content/resample_{label}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
