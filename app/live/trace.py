"""
trace.py — turn a session trace into numbers and files that can be compared.

`LiveSession(trace=True)` records what happened and when. This module

  * `summarise()` — reduces a trace to the latencies the product is judged on:
    how long the engine takes to give the first frame of a sentence once its
    audio is ready (cold and warm kept apart), how fast it renders, how long
    after the user stops the reply is heard, how fast an interruption stops the
    old answer, and whether every frame was shown with the audio it was made for.
  * `export()` — writes a recording's evidence next to it: the user's and the
    avatar's audio as *separate* files (a mixed track cannot tell a listening
    avatar from a broken one), the mix, the timeline and a run descriptor.

Times between user speech and avatar output are counted on the microphone
clock — samples in against frames out — which is real time when the session is
fed at real-time pace and is exact either way. A number that the trace cannot
give is None, not zero.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import wave
from pathlib import Path
from typing import List, Optional

from .contract import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME


def _stats(values, digits: int = 1) -> Optional[dict]:
    import numpy as np

    v = [float(x) for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(float(np.mean(v)), digits), "p50": round(float(np.percentile(v, 50)), digits),
            "p95": round(float(np.percentile(v, 95)), digits), "p99": round(float(np.percentile(v, 99)), digits),
            "max": round(max(v), digits)}


def summarise(trace: List[dict], segments: Optional[List[dict]] = None) -> dict:
    """Latency and integrity figures of one traced session.

    segments: what the harness played into the microphone, as
    [{"kind": "user" | "barge_in", "start_sample": …, "end_sample": …}] at 16 kHz.
    Without them the two user-relative latencies are None.
    """
    by = lambda kind: [r for r in trace if r["kind"] == kind]  # noqa: E731
    ms = lambda samples: round(1000.0 * samples / SAMPLE_RATE, 1)  # noqa: E731
    renders, shown = by("render"), by("present")
    voiced = [r for r in shown if r.get("voiced")]
    done = [r for r in renders if r.get("frames")]
    cold = [r for r in done if r.get("cold")]
    warm = [r for r in done if not r.get("cold")]

    def fps(rs):
        spent = sum(r["ms"] for r in rs)
        return round(1000.0 * sum(r["frames"] for r in rs) / spent, 2) if spent > 0 else None

    out = {
        "frames_shown": len(shown), "frames_spoken": len(voiced),
        "sentences_rendered": len(renders),
        # cut short by the engine — a sentence the user interrupted is not the engine's fault
        "sentences_incomplete": sum(not r.get("complete") and not r.get("interrupted") for r in renders),
        "sentences_interrupted": sum(bool(r.get("interrupted")) for r in renders),
        "errors": [r.get("message") for r in by("error")],
        # the engine: input audio ready → first frame, and throughput
        "audio_to_first_frame_ms": {"cold": cold[0]["first_frame_ms"] if cold else None,
                                    "warm": _stats(r["first_frame_ms"] for r in warm)},
        "render_ms_per_frame": {"cold": cold[0]["ms_per_frame"] if cold else None,
                                "warm": _stats((r["ms_per_frame"] for r in warm), 2)},
        "render_fps_warm": fps(warm),
        "render_fps_all": fps(done),
        "frame_wait_ms": {"p95_worst_sentence": max((r["frame_wait_ms_p95"] for r in done), default=None),
                          "max": max((r["frame_wait_ms_max"] for r in done), default=None)},
        # playout
        "queue_ms": _stats(r.get("queue_ms") for r in voiced),
        "present_ms": _stats((r.get("present_ms") for r in shown), 2),
        "stalled_mid_sentence": sum(r.get("stall") == "underrun" for r in shown),
        "waiting_between_sentences": sum(r.get("stall") == "gap" for r in shown),
    }

    # every frame with the audio it was made for
    faults = 0
    for r in renders:
        got = [p["frame"] for p in voiced if p["epoch"] == r["epoch"] and p["sentence"] == r["sentence"]]
        if got != list(range(len(got))):
            faults += 1                                   # out of order or repeated
    interrupted = {r["epoch"] for r in by("turn_end") if r.get("interrupted")}
    short = [r for r in renders if r["epoch"] not in interrupted and r.get("complete")
             and sum(p["epoch"] == r["epoch"] and p["sentence"] == r["sentence"] for p in voiced) != r["frames_expected"]]
    out["sentences_shown_out_of_order"] = faults
    out["sentences_not_shown_in_full"] = len(short)
    out["frames_paired_with_their_audio"] = bool(renders) and not faults and not short and not out["sentences_incomplete"]

    # user stops talking → reply is heard
    starts = [r for r in by("turn_start") if r.get("source") == "audio"]
    users = [s for s in (segments or [])]
    replies = []
    for st in starts:
        first = next((p for p in voiced if p["epoch"] == st["epoch"]), None)
        before = [s for s in users if s["end_sample"] <= st["mic_sample"]]
        if first is not None and before:
            replies.append(ms(first["mic_sample"] - SAMPLES_PER_FRAME - before[-1]["end_sample"]))
    out["end_of_speech_to_reply_ms"] = _stats(replies) if replies else None
    out["end_of_speech_to_reply_each_ms"] = replies or None

    # user interrupts → last frame of the old answer
    stops, stale = [], 0
    for b in by("barge_in"):
        old = [p for p in voiced if p["epoch"] == b["epoch"]]
        stale += sum(p["out_frame"] >= b["out_frame"] for p in old)
        seg = [s for s in users if s["kind"] == "barge_in" and s["start_sample"] <= b["mic_sample"]]
        if old and seg:
            last = max((p for p in old if p["out_frame"] < b["out_frame"]), key=lambda p: p["out_frame"], default=None)
            if last is not None:
                stops.append(ms(last["mic_sample"] - seg[-1]["start_sample"]))
    out["barge_ins"] = len(by("barge_in"))
    out["barge_in_to_silence_ms"] = _stats(stops) if stops else None
    out["stale_frames_after_barge_in"] = stale if by("barge_in") else None
    return out


def write_wav(path, pcm, rate: int) -> str:
    """16-bit mono WAV; returns the SHA-256 of the samples written."""
    import numpy as np

    data = (np.clip(np.asarray(pcm, np.float32), -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data)
    return hashlib.sha256(data).hexdigest()


def hardware() -> dict:
    """What this ran on — enough to read a latency, nothing that names the machine's owner."""
    import os

    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu": platform.processor() or None,
            "cpu_cores": os.cpu_count(), "python": platform.python_version(), "torch": None, "cuda": False, "gpu": None}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    except Exception:  # noqa: BLE001 — no torch here is an answer too
        pass
    return info


def git_commit(root) -> Optional[str]:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(root),
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev.stdout.strip() + ("+uncommitted" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def export(folder, session, *, mic, voice, out_rate: int, segments: Optional[List[dict]] = None,
           run: Optional[dict] = None) -> dict:
    """Write user.wav, avatar.wav, mixed.wav, timeline.jsonl and run.json into `folder`.

    mic: everything fed to the session (16 kHz). voice: everything it returned
    (out_rate), silence where it said nothing. Both start at output frame 0, so
    frame i of the video covers samples [i*640, (i+1)*640) of user.wav and
    [i*960, (i+1)*960) of avatar.wav at the default rates.
    """
    import numpy as np

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mic, voice = np.asarray(mic, np.float32), np.asarray(voice, np.float32)
    up = np.interp(np.linspace(0, max(1, len(mic)) - 1, int(round(len(mic) * out_rate / float(SAMPLE_RATE)))),
                   np.arange(len(mic)), mic).astype(np.float32) if len(mic) else mic
    n = min(len(up), len(voice))
    files = {"user.wav": {"rate": SAMPLE_RATE, "sha256": write_wav(folder / "user.wav", mic, SAMPLE_RATE)},
             "avatar.wav": {"rate": out_rate, "sha256": write_wav(folder / "avatar.wav", voice, out_rate)},
             "mixed.wav": {"rate": out_rate, "sha256": write_wav(folder / "mixed.wav", up[:n] + voice[:n], out_rate)}}
    with open(folder / "timeline.jsonl", "w", encoding="utf-8") as f:
        for s in segments or []:
            f.write(json.dumps(dict(s, kind="user_speech", role=s["kind"]), ensure_ascii=False) + "\n")
        for r in session.trace:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    doc = dict(run or {})
    doc.update(
        clock={"fps": FPS, "mic_rate": SAMPLE_RATE, "mic_samples_per_frame": SAMPLES_PER_FRAME,
               "out_rate": out_rate, "out_samples_per_frame": out_rate // FPS},
        hardware=hardware(), files=files, user_speech=segments or [],
        trace_records=len(session.trace), trace_records_dropped=session.trace_dropped,
        summary=summarise(session.trace, segments), turns=session.metrics)
    (folder / "run.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def load(folder) -> dict:
    """What `export()` wrote, for the lab: run descriptor, timeline, and per-frame flags."""
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    timeline = [json.loads(line) for line in (folder / "timeline.jsonl").read_text(encoding="utf-8").splitlines() if line]
    shown = sorted((r for r in timeline if r["kind"] == "present"), key=lambda r: r["out_frame"])
    return {"run": run, "timeline": timeline,
            "voiced": [bool(r.get("voiced")) for r in shown],
            "sentence_starts": [r["out_frame"] for r in shown if r.get("voiced") and r.get("frame") == 0],
            "user_wav": folder / "user.wav", "avatar_wav": folder / "avatar.wav"}
