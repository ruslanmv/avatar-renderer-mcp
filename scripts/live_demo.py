#!/usr/bin/env python3
"""
live_demo.py — run one real conversation turn through app.live and record it.

There is no microphone here: the "user" is a recorded (or synthesised) question,
fed to the session in 40 ms pieces at real-time pace, exactly as a browser would
send it. Everything else is the live path — turn detection, speech recognition,
the language model, the voice, the avatar engine — so the latencies printed at
the end are the ones a person would feel on this machine.

    python scripts/live_demo.py --portrait notebook_assets/avatars/professional.png \
        --user-text "Hi! Can you tell me what you can help me with?" --out output/live_demo/demo.mp4

    --barge-in "Sorry, one more thing."   interrupt the avatar 1.5 s into its answer
    --reply "…"                           scripted answer instead of the language model; it may carry
                                          the tone tags the model writes: "[warm] Sure. [sorry] I can't…"
    --no-captions                         leave out the strip that says who is talking

The recording mixes the user's microphone and the avatar's voice into one track,
so a strip under the picture says whose voice it is — while the user talks the
avatar is listening, and its mouth is rightly closed.
    --fast                                do not pace to real time (latencies are then not meaningful)

For measurement (the handoff's Phase 0):

    --fixture natural15|long60|listen_only|barge_in
                                          a fixed conversation from app/live/fixtures.py. Its audio is
                                          synthesised once and then reused sample for sample (kept under
                                          output/fixtures), so two engines are compared on identical PCM
    --engine-opt restore=off              an option for engine.open() (repeat) — the variant under test
    --trace-dir output/live_demo/run1     also write user.wav, avatar.wav, mixed.wav, timeline.jsonl and
                                          run.json there: separate tracks, every frame shown with its
                                          sentence, frame number and sample position, the stage timings,
                                          the hardware, the commit and the checksum of every audio used
    --audio-cache DIR                     keep and reuse synthesised audio in DIR without a fixture
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _tail_frames(track, fps):
    """Count silence already played since the last audible avatar frame."""
    import numpy as np

    for silent, block in enumerate(reversed(track[-fps:])):
        if np.any(np.abs(block) > 0.003):
            return fps - silent
    return max(0, fps - len(track))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--portrait", default=str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    ap.add_argument("--out", default=str(ROOT / "output" / "live_demo" / "demo.mp4"))
    ap.add_argument("--user-audio", help="wav/mp3 of the user speaking")
    ap.add_argument("--user-text", default="Hi! Can you tell me in a few words what you can help me with?")
    ap.add_argument("--user-voice", default="en-US-AvaNeural")
    ap.add_argument("--voice", default=None, help="the avatar's voice")
    ap.add_argument("--engine", default=None)
    ap.add_argument("--reply", default=None, help="scripted answer (skips the language model)")
    ap.add_argument("--asr-model", default=None)
    ap.add_argument("--barge-in", default=None, help="text the user says to interrupt the answer")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-captions", action="store_true")
    ap.add_argument("--fixture", default=None, help="a fixed conversation from app/live/fixtures.py")
    ap.add_argument("--engine-opt", action="append", default=[], metavar="KEY=VALUE",
                    help="option passed to engine.open() (repeat)")
    ap.add_argument("--trace-dir", default=None, help="write separate tracks, timeline and run descriptor here")
    ap.add_argument("--audio-cache", default=None, help="folder of frozen synthesised audio (default with --fixture)")
    a = ap.parse_args()

    import numpy as np

    from app.live import live_registry
    from app.live.turn import TurnConfig
    from app.live.contract import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME
    from app.live import fixtures
    from app.live import trace as tracing
    from app.live.providers import ClaudeLLM, EdgeTTS, FasterWhisperASR, FrozenTTS, ScriptedLLM
    from app.live.session import OUT_PER_FRAME, OUT_RATE, LiveSession

    fixture, barge_after, second = None, 1.5, "Of course. Go ahead."
    if a.fixture:
        try:
            fixture = fixtures.turn(a.fixture)
        except KeyError as exc:
            raise SystemExit(str(exc.args[0]))
        a.user_text, a.user_audio, a.reply = fixture["user"], None, fixture["reply"]
        a.barge_in = fixture.get("barge_in")
        barge_after, second = fixture.get("barge_after_s", barge_after), fixture.get("second_reply", second)
        a.user_voice, a.voice = fixtures.USER_VOICE, a.voice or fixtures.AVATAR_VOICE
    cache = a.audio_cache or (str(fixtures.CACHE) if fixture else None)
    options = {}
    for item in a.engine_opt:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"bad --engine-opt {item!r}: expected KEY=VALUE")
        low = value.lower()
        options[key] = low == "true" if low in ("true", "false") else (
            int(value) if value.lstrip("-").isdigit() else value)
    user_voice = FrozenTTS(cache, a.user_voice) if cache else None

    def decode(path_or_bytes, rate):
        cmd = ["ffmpeg", "-loglevel", "error", "-i", "pipe:0" if isinstance(path_or_bytes, bytes) else path_or_bytes,
               "-f", "f32le", "-ac", "1", "-ar", str(rate), "pipe:1"]
        raw = subprocess.run(cmd, input=path_or_bytes if isinstance(path_or_bytes, bytes) else None,
                             stdout=subprocess.PIPE, check=True).stdout
        return np.frombuffer(raw, np.float32).copy()

    def user_speech(text):
        tts = user_voice or EdgeTTS(a.user_voice)
        pcm = tts.synthesize(text)                       # 24 kHz
        return LiveSession._resample(type("R", (), {"_np": np})(), pcm, OUT_RATE, SAMPLE_RATE)

    engine = live_registry.get(a.engine) if a.engine else live_registry.pick()
    print(f"engine: {engine.name}  ({engine.info()['license']})")
    t = time.time()
    portrait = fixtures.portrait(a.portrait)
    avatar = engine.open(str(portrait), **options)
    asr = FasterWhisperASR(a.asr_model)
    tts = FrozenTTS(cache, a.voice) if cache else EdgeTTS(a.voice)
    if a.reply:
        llm, llm_name = ScriptedLLM([a.reply, second]), "scripted reply"
    else:
        llm = ClaudeLLM()
        llm_name = f"Claude ({llm.model}, effort {llm.effort})"
    ready_s = time.time() - t
    print(f"ready in {ready_s:.1f}s — asr: faster-whisper, llm: {llm_name}, "
          f"tts: edge-tts{' (frozen audio: ' + str(cache) + ')' if cache else ''}")
    turn = TurnConfig(end_ms=fixture["end_ms"]) if fixture and "end_ms" in fixture else None
    session = LiveSession(avatar, asr=asr, llm=llm, tts=tts, turn=turn, trace=bool(a.trace_dir))

    question = decode(a.user_audio, SAMPLE_RATE) if a.user_audio else user_speech(a.user_text)
    barge = user_speech(a.barge_in) if a.barge_in else None
    rng = np.random.default_rng(0)
    room = lambda n: (rng.standard_normal(n) * 0.0008).astype(np.float32)   # noqa: E731  quiet room tone

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import cv2

    w, h = avatar.size
    strip = 0 if a.no_captions else 56
    video_tmp = out.with_suffix(".video.mp4")
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h + strip}",
         "-r", str(FPS), "-i", "pipe:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
         "-pix_fmt", "yuv420p", str(video_tmp)], stdin=subprocess.PIPE)

    mic_track, voice_track, events = [], [], []
    spoken = []                    # what the user said, in microphone samples: the lab's "user is talking"
    start = time.time()
    frames = 0
    who = {"user": False, "line": "", "tone": ""}
    gave_up = []                   # waits that ran out: the recording is then not the whole conversation

    def captioned(img, state):
        """The frame with a strip underneath: who is talking, and what the avatar is doing."""
        if not strip:
            return img
        canvas = np.zeros((h + strip, w, 3), np.uint8)
        canvas[:h] = img
        if who["user"]:
            label, colour, text = "USER (microphone)", (120, 220, 120), "the avatar is listening"
        else:
            label, colour = "AVATAR: " + state, (255, 190, 110)
            text = (f"[{who['tone']}] " if who["tone"] else "") + who["line"] if state == "speaking" else ""
        cv2.putText(canvas, label, (12, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        cv2.putText(canvas, text[:92], (12, h + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (225, 225, 225), 1, cv2.LINE_AA)
        return canvas

    def feed(mic):
        """One 40 ms piece of microphone, paced to the wall clock."""
        nonlocal frames
        if not a.fast:
            delay = start + frames / FPS - time.time()
            if delay > 0:
                time.sleep(delay)
        tick = session.step(mic)
        for ev in tick.events:
            if ev["type"] == "say":
                who["line"], who["tone"] = ev["text"], ev.get("emotion") or ""
        for img in tick.frames:
            enc.stdin.write(captioned(img, tick.state).tobytes())
        frames += len(tick.frames)
        mic_track.append(mic)
        voice_track.append(tick.audio if tick.audio is not None
                           else np.zeros(len(tick.frames) * OUT_PER_FRAME, np.float32))
        for ev in tick.events:
            ev = dict(ev, at=round(frames / FPS, 2))
            events.append(ev)
            if ev["type"] in ("transcript", "say", "barge_in", "error", "user_speaking"):
                tone = f"  ({ev['emotion']}, from {ev.get('tone_from')})" if ev.get("emotion") else ""
                print(f"  [{ev['at']:6.2f}s] {ev['type']}: {ev.get('text') or ev.get('message') or ''}{tone}")
        return tick

    def play(pcm, kind="user", text=None):
        who["user"] = True
        begin = frames * SAMPLES_PER_FRAME
        for k in range(0, len(pcm), SAMPLES_PER_FRAME):
            chunk = pcm[k:k + SAMPLES_PER_FRAME]
            mic = room(SAMPLES_PER_FRAME)
            mic[:len(chunk)] += chunk
            feed(mic)
        loud = np.flatnonzero(np.abs(pcm) > max(0.01, 0.02 * float(np.abs(pcm).max()))) if len(pcm) else []
        if len(loud):              # where the voice is, not the padding around it
            spoken.append({"kind": kind, "text": text, "start_sample": begin + int(loud[0]),
                           "end_sample": begin + int(loud[-1]) + 1})
        who["user"] = False

    def wait(seconds=None, until_listening=False, limit=120.0):
        t0 = frames
        while True:
            tick = feed(room(SAMPLES_PER_FRAME))
            done = (frames - t0) / FPS
            if seconds is not None and done >= seconds:
                return
            if until_listening and tick.state == "listening" and not session.turn.in_speech and done > 1.0:
                return
            if done > limit:
                print(f"  (gave up waiting after {limit:.0f} s of video: the answer is not complete)")
                gave_up.append(round(frames / FPS, 2))
                return

    wait(1.5)                      # the avatar idles
    play(question, text=None if a.user_audio else a.user_text)   # the user asks
    if barge is not None:
        while session.state != "speaking" and (time.time() - start) < 120:
            feed(room(SAMPLES_PER_FRAME))
        wait(barge_after)
        play(barge, "barge_in", a.barge_in)   # …and interrupts the answer
    wait(until_listening=True)
    # Only add missing silence after the full reply has drained. Keep trace and MP4 aligned.
    for _ in range(_tail_frames(voice_track, FPS)):
        feed(room(SAMPLES_PER_FRAME))

    wall = time.time() - start
    enc.stdin.close()
    enc.wait()
    session.close()

    mic = LiveSession._resample(type("R", (), {"_np": np})(), np.concatenate(mic_track), SAMPLE_RATE, OUT_RATE)
    voice = np.concatenate(voice_track)
    n = min(len(mic), len(voice))
    mix = np.clip(mic[:n] + voice[:n], -1.0, 1.0)
    wav_tmp = out.with_suffix(".audio.wav")
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(OUT_RATE)
        wf.writeframes((mix * 32767).astype(np.int16).tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_tmp), "-i", str(wav_tmp),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
                    str(out)], check=True)
    video_tmp.unlink()
    wav_tmp.unlink()

    report = {"engine": engine.name, "llm": llm_name, "video_seconds": round(frames / FPS, 2),
              "wall_seconds": round(wall, 2), "paced_to_real_time": not a.fast, "complete": not gave_up,
              "turns": session.metrics, "events": events}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{out}  ({frames / FPS:.1f}s of video in {wall:.1f}s)")
    if a.trace_dir:
        def shown(path):           # inside the repository: relative; elsewhere: the name only
            try:
                return Path(path).resolve().relative_to(ROOT).as_posix()
            except ValueError:
                return Path(path).name

        run = {
            "engine": engine.name, "engine_options": options, "engine_info": engine.info(),
            "variant": {"restore": getattr(avatar, "restore", None)},
            "portrait": shown(portrait), "fixture": a.fixture, "video": shown(out),
            "caption_strip_px": strip, "llm": llm_name,
            "asr": "faster-whisper" + (f" ({a.asr_model})" if a.asr_model else ""),
            "tts": {"voice": a.voice, "frozen": bool(cache), "sentences": getattr(tts, "used", None)},
            "user_voice": {"voice": None if a.user_audio else a.user_voice,
                           "sentences": getattr(user_voice, "used", None)},
            "paced_to_real_time": not a.fast, "ready_seconds": round(ready_s, 1),
            "complete": not gave_up, "gave_up_waiting_at_s": gave_up,
            "video_seconds": round(frames / FPS, 2), "wall_seconds": round(wall, 2),
            "commit": tracing.git_commit(ROOT),
            "session": {"barge_in": session.barge_in, "barge_ms": session.barge_ms,
                        "end_of_turn_ms": session.turn.cfg.end_ms, "start_ms": session.turn.cfg.start_ms},
            "missing_fixtures": fixtures.MISSING,
        }
        doc = tracing.export(a.trace_dir, session, mic=np.concatenate(mic_track), voice=voice, out_rate=OUT_RATE,
                             segments=spoken, run=run)
        s = doc["summary"]
        show = lambda d: "-" if not d else f"p50 {d['p50']} / p95 {d['p95']} / max {d['max']} (n={d['n']})"  # noqa: E731
        print(f"trace: {a.trace_dir}  ({doc['trace_records']} records)\n"
              f"  engine, audio ready → first frame: cold {s['audio_to_first_frame_ms']['cold']} ms | "
              f"warm {show(s['audio_to_first_frame_ms']['warm'])} ms\n"
              f"  render: cold {s['render_ms_per_frame']['cold']} ms/frame | warm {show(s['render_ms_per_frame']['warm'])} "
              f"ms/frame = {s['render_fps_warm']} fps\n"
              f"  end of user speech → reply heard: {s['end_of_speech_to_reply_each_ms']} ms | "
              f"interruption → silence: {show(s['barge_in_to_silence_ms'])} ms, "
              f"stale frames after it: {s['stale_frames_after_barge_in']}\n"
              f"  frames paired with their audio: {s['frames_paired_with_their_audio']} | stalled mid-sentence: "
              f"{s['stalled_mid_sentence']} | errors: {len(s['errors'])}")
    for i, m in enumerate(session.metrics, 1):
        heard = m.get("end_of_turn_wait_ms", 0) + m.get("response_ms", 0)
        print(f"turn {i}: asr {m.get('asr_ms', '-')} ms | first LLM token {m.get('llm_first_token_ms', '-')} ms | "
              f"first voice audio {m.get('tts_first_audio_ms', '-')} ms | first frame {m.get('response_ms', '-')} ms "
              f"after end of turn (+{m.get('end_of_turn_wait_ms', 0)} ms silence wait = {heard} ms felt)\n"
              f"        engine {m.get('engine_speed') or '-'}x real time | {m['frames']} frames spoken, "
              f"{m['underruns']} stalled mid-sentence, {m['gap_frames']} waiting between sentences | "
              f"interrupted={m['interrupted']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
