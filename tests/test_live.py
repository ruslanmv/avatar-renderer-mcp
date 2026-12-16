"""
tests/test_live.py — the live (conversational) avatar layer, app/live.

No model weights, no network, no GPU: the avatar engine, speech recogniser,
language model and voice are small fakes, and the session runs single-threaded
so every step is deterministic.
"""
import json
import math
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from app.live import live_registry  # noqa: E402
from app.live.contract import SAMPLE_RATE, SAMPLES_PER_FRAME, StreamFrame, StreamSession  # noqa: E402
from app.live.providers import EchoLLM, ScriptedLLM  # noqa: E402
from app.live.session import OUT_PER_FRAME, OUT_RATE, LiveSession, _Out, sentences  # noqa: E402
from app.live.turn import TurnConfig, TurnDetector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ── fakes ────────────────────────────────────────────────────────────────────
class FakeAvatar(StreamSession):
    size = (8, 8)

    def __init__(self):
        self.fed, self.resets, self.nods, self.modes = 0, 0, 0, []
        self.directed, self.performed = [], []

    def feed(self, pcm16k, final=False, direction=None):
        self.directed.append(direction)
        for i in range(len(pcm16k) // SAMPLES_PER_FRAME):
            self.fed += 1
            yield StreamFrame(np.full((8, 8, 3), 200, np.uint8), i, 0.5)

    def present(self, frame, *, mode="idle", energy=0.0):
        self.modes.append(mode)
        return frame.image if frame is not None else np.zeros((8, 8, 3), np.uint8)

    def nod(self):
        self.nods += 1

    def perform(self, direction):
        self.performed.append(direction)

    def reset(self):
        self.resets += 1


class FakeASR:
    def __init__(self, text="what time is it"):
        self.text, self.heard = text, []

    def transcribe(self, pcm):
        self.heard.append(len(pcm))
        return self.text


class FakeTTS:
    """0.4 s of tone per sentence, padded with silence the session should trim."""

    def __init__(self):
        self.said = []

    def synthesize(self, text):
        self.said.append(text)
        tone = 0.3 * np.sin(np.arange(int(OUT_RATE * 0.4)) * 2 * math.pi * 220 / OUT_RATE)
        pad = np.zeros(OUT_RATE // 2, np.float32)
        return np.concatenate([pad, tone.astype(np.float32), pad])


def silence(seconds):
    return (np.random.default_rng(1).standard_normal(int(SAMPLE_RATE * seconds)) * 0.0005).astype(np.float32)


def speech(seconds):
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (0.25 * np.sin(2 * math.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * math.pi * 3 * t))).astype(np.float32)


def drive(session, pcm):
    """Feed audio in 40 ms pieces, as the browser does; collect everything that comes back."""
    frames, events, voiced = 0, [], 0
    for k in range(0, len(pcm) - SAMPLES_PER_FRAME + 1, SAMPLES_PER_FRAME):
        tick = session.step(pcm[k:k + SAMPLES_PER_FRAME])
        assert len(tick.frames) == 1
        assert tick.audio is None or len(tick.audio) == OUT_PER_FRAME
        frames += 1
        voiced += tick.audio is not None
        events += tick.events
    return frames, events, voiced


def make(**kw):
    avatar = FakeAvatar()
    kw.setdefault("asr", FakeASR())
    kw.setdefault("llm", ScriptedLLM(["It is noon. Anything else?", "Sure."]))
    kw.setdefault("tts", FakeTTS())
    return LiveSession(avatar, threaded=False, **kw), avatar


# ── sentence splitter ────────────────────────────────────────────────────────
def test_sentences_split_as_soon_as_a_sentence_is_complete():
    toks = ["It costs 3", ".5 euros. ", "Is that", " okay? Yes"]
    assert list(sentences(toks)) == ["It costs 3.5 euros.", "Is that okay?", "Yes"]


def test_first_sentence_does_not_wait_for_the_whole_reply():
    seen = []

    def stream():
        yield "Hello there. "
        seen.append("second piece requested")
        yield "More follows."

    gen = sentences(stream())
    assert next(gen) == "Hello there." and not seen


def test_long_clause_is_cut_so_the_voice_is_not_held_back():
    parts = list(sentences(["word, " * 60]))
    assert len(parts) > 1 and all(len(p) <= 141 for p in parts)


# ── turn detection ───────────────────────────────────────────────────────────
def test_turn_detector_reports_start_and_end_with_the_utterance():
    det = TurnDetector()
    kinds, audio = [], None
    for chunk in (silence(0.6), speech(1.2), silence(1.2)):
        for ev in det.push(chunk):
            kinds.append(ev.kind)
            audio = ev.audio if ev.kind == "speech_end" else audio
    assert kinds[0] == "speech_start" and kinds[-1] == "speech_end"
    assert 1.2 <= len(audio) / SAMPLE_RATE <= 1.9          # speech + pre-roll + a short tail
    assert not det.in_speech


def test_room_noise_and_a_click_do_not_start_a_turn():
    det = TurnDetector()
    click = silence(1.0)
    click[8000:8160] = 0.5                                  # 10 ms click
    assert [e.kind for e in det.push(silence(2.0)) + det.push(click)] == []


def test_short_gap_inside_speech_is_a_pause_not_the_end():
    det = TurnDetector()
    kinds = []
    for chunk in (silence(0.5), speech(0.8), silence(0.35), speech(0.8), silence(1.2)):
        kinds += [e.kind for e in det.push(chunk)]
    assert kinds.count("speech_end") == 1 and "pause" in kinds


def test_learned_end_of_turn_hook_moves_the_wait():
    quick = TurnDetector(TurnConfig(), end_of_turn=lambda audio: 1.0)
    slow = TurnDetector(TurnConfig(), end_of_turn=lambda audio: 0.0)

    def wait_ms(det):
        det.push(silence(0.5))
        det.push(speech(1.0))
        for i in range(100):                                # 20 ms at a time
            if any(e.kind == "speech_end" for e in det.push(silence(0.02))):
                return (i + 1) * 20
        return None

    q, s = wait_ms(quick), wait_ms(slow)
    assert q is not None and s is not None and q < s


# ── the conversation loop ────────────────────────────────────────────────────
def test_one_turn_listen_think_speak_listen():
    session, avatar = make()
    n1, ev1, v1 = drive(session, np.concatenate([silence(0.6), speech(1.0), silence(1.0)]))
    n2, ev2, v2 = drive(session, silence(4.0))
    events = ev1 + ev2
    kinds = [e["type"] for e in events]
    assert v1 + v2 > 0 and n1 + n2 == int(6.6 * 25)        # exactly one frame per 40 ms, always
    assert [e["text"] for e in events if e["type"] == "transcript"] == ["what time is it"]
    assert [e["text"] for e in events if e["type"] == "say"] == ["It is noon.", "Anything else?"]
    assert kinds.index("transcript") < kinds.index("say")
    assert session.state == "listening"
    assert session.history == [{"role": "user", "content": "what time is it"},
                               {"role": "assistant", "content": "It is noon. Anything else?"}]
    turn = session.metrics[-1]
    assert turn["frames"] == v1 + v2 and turn["underruns"] == 0 and not turn["interrupted"]
    assert turn["end_of_turn_wait_ms"] == session.turn.cfg.end_ms
    assert "speaking" in avatar.modes and "idle" in avatar.modes


def test_demo_roles_listens_through_greeting_pause_then_speaks_only_the_reply():
    from app.live import fixtures

    demo = fixtures.turn("demo_roles")
    tts = FakeTTS()
    session, avatar = make(asr=FakeASR(demo["user"]), llm=ScriptedLLM([demo["reply"]]),
                           tts=tts, turn=TurnConfig(end_ms=demo["end_ms"]))
    mic = np.concatenate([silence(0.4), speech(0.6), silence(0.8), speech(3.0)])
    _, _, voiced = drive(session, mic)
    assert voiced == avatar.fed == 0
    assert "listening" in avatar.modes and "speaking" not in avatar.modes
    _, events, voiced = drive(session, silence(6.0))
    assert voiced > 0 and session.state == "listening"
    assert [e["text"] for e in events if e["type"] == "transcript"] == [demo["user"]]
    assert tts.said == fixtures.lines("demo_roles")["avatar"]
    assert demo["user"] not in tts.said and fixtures.USER_VOICE != fixtures.AVATAR_VOICE


def test_demo_tail_counts_existing_silence():
    from scripts.live_demo import _tail_frames

    spoken, quiet = np.ones(OUT_PER_FRAME), np.zeros(OUT_PER_FRAME)
    assert _tail_frames([spoken], 25) == 25
    assert _tail_frames([spoken] + [quiet] * 6, 25) == 19
    assert _tail_frames([spoken] + [quiet] * 28, 25) == 0
    assert _tail_frames([spoken] + [quiet] * 28 + [spoken], 25) == 25


def test_voice_padding_is_trimmed():
    session, _ = make()
    session.say("Hello.")
    _, _, voiced = drive(session, silence(3.0))
    # FakeTTS returns 0.4 s of tone inside 1.4 s of clip; ~0.62 s should remain.
    assert 12 <= voiced <= 18


def test_barge_in_stops_the_avatar_and_starts_a_new_turn():
    session, avatar = make(llm=ScriptedLLM(["One. Two. Three. Four. Five. Six. Seven. Eight.", "Okay."]))
    drive(session, np.concatenate([silence(0.6), speech(1.0), silence(1.2)]))
    assert session.state == "speaking"
    _, events, _ = drive(session, np.concatenate([speech(1.0), silence(1.0)]))
    kinds = [e["type"] for e in events]
    assert "barge_in" in kinds
    assert avatar.resets == 1
    assert session.metrics[0]["interrupted"] is True
    # what was actually said before the interruption is what goes into the history
    assert session.history[1]["role"] == "assistant"
    assert len(session.history[1]["content"]) < len("One. Two. Three. Four. Five. Six. Seven. Eight.")
    assert kinds.count("transcript") == 1                   # the interruption became the next question


def test_barge_in_can_be_switched_off():
    session, avatar = make(barge_in=False, llm=ScriptedLLM(["One. Two. Three. Four. Five. Six."]))
    drive(session, np.concatenate([silence(0.6), speech(1.0), silence(1.2)]))
    _, events, _ = drive(session, speech(0.8))
    assert "barge_in" not in [e["type"] for e in events] and avatar.resets == 0


def test_typed_message_and_echo_stand_in():
    session, _ = make(llm=EchoLLM())
    session.user_text("ping")
    _, events, voiced = drive(session, silence(3.0))
    assert [e["text"] for e in events if e["type"] == "say"] == ["You said: ping"]
    assert voiced > 0


def test_a_failing_provider_is_reported_not_hidden():
    class Broken:
        def synthesize(self, text):
            raise RuntimeError("voice service down")

    session, _ = make(tts=Broken())
    session.user_text("hello")
    _, events, voiced = drive(session, silence(1.0))
    assert voiced == 0 and session.state == "listening"
    assert [e["message"] for e in events if e["type"] == "error"] == ["voice service down"]


def test_nod_while_the_user_pauses():
    session, avatar = make()
    drive(session, np.concatenate([silence(0.5), speech(0.8), silence(0.35), speech(0.8)]))
    assert avatar.nods == 1


def test_playout_buffer_holds_a_sentence_a_slow_engine_cannot_finish_in_time():
    session, _ = make()
    session.state, session._epoch = "speaking", 1
    frame = StreamFrame(np.zeros((8, 8, 3), np.uint8), 0)
    audio = np.zeros(OUT_PER_FRAME, np.float32)

    def buffered(n, total):
        session._buf.clear()
        session._buf.extend(_Out(1, "frame", frame, audio, "s" if i == 0 else None, total if i == 0 else 0)
                            for i in range(n))

    session._speed = session._speed_avg = None
    buffered(8, 100)
    assert not session._ready()                             # engine not timed yet
    session._speed = 0.5                                    # half real time
    assert not session._ready()                             # 8 of 100 frames is not enough…
    buffered(70, 100)
    assert session._ready()                                 # …70 is (needs ~66)
    session._speed = 4.0                                    # a GPU: start at once
    buffered(2, 100)
    assert session._ready()
    session._speed, session._speed_avg = 4.0, 0.5           # but trust the slower long-run figure
    assert not session._ready()
    session._speed = 0.1
    buffered(10, 10)
    assert session._ready()                                 # fully rendered always plays


# ── performance direction: what the sentence says decides how it is performed ──
def test_tone_tag_is_read_and_never_spoken():
    from app.live.direction import split_tag

    assert split_tag("[warm] Sure, happy to help.") == ("warm", "Sure, happy to help.")
    assert split_tag("No tag here.") == (None, "No tag here.")
    assert split_tag("[whispering] Hello [SORRY] there.") == ("sorry", "Hello there.")   # unknown tags go too


def test_cues_follow_the_words():
    from app.live.direction import direct

    def kinds(d):
        return [c.kind for c in d.cues]

    yes = direct("Yes, of course I can do that.")
    assert "nod" in kinds(yes) and "shake" not in kinds(yes)
    no = direct("I'm sorry, I can not make phone calls yet.")
    assert no.emotion == "sorry" and "shake" in kinds(no) and "nod" not in kinds(no)
    ask = direct("What would you like to start with?")
    assert ask.emotion == "curious" and ask.act == "question"
    assert {"tilt", "brow"} <= set(kinds(ask))
    for d in (yes, no, ask):
        assert kinds(d)[-1] == "blink" and d.cues[-1].at >= d.duration      # a blink as the sentence ends
        assert all(0.0 <= c.at <= d.duration + 0.5 for c in d.cues)


def test_short_question_does_not_stack_brows_and_roll_on_curiosity():
    from app.live.direction import TARGETS, direct

    d = direct("[curious] Ready?")
    brows = [c for c in d.cues if c.kind == "brow"]
    assert len(brows) == 1
    tilt = next(c for c in d.cues if c.kind == "tilt")
    assert brows[0].amount + d.intensity * TARGETS["curious"]["brow"] <= 0.81
    assert tilt.amount + 0.5 * d.intensity * TARGETS["curious"]["tilt"] <= 0.81


def test_cues_land_on_the_words_the_voice_reports():
    from app.live.direction import direct

    rate = 24000
    voice = np.zeros(rate * 3, np.float32)
    words = [(0.2, 0.2, "I"), (0.5, 0.3, "really"), (1.9, 0.5, "important"), (2.5, 0.3, "thing")]
    for a, dur, _ in words:                                  # "important" is the loud one
        k = slice(int(a * rate), int((a + dur) * rate))
        voice[k] = (0.8 if a == 1.9 else 0.2) * np.sin(np.arange(k.stop - k.start) * 0.05)
    d = direct("I really important thing.", voice, rate, words)
    beats = [c for c in d.cues if c.kind == "beat"]
    assert beats and any(1.6 <= c.at <= 2.4 for c in beats)   # the dip bottoms out inside the stressed word
    tagged = direct("It is fine.", voice, rate, words, emotion="concerned")
    assert tagged.emotion == "concerned" and tagged.source == "tag"


def test_session_strips_tags_and_hands_the_direction_to_the_avatar():
    tts = FakeTTS()
    session, avatar = make(llm=ScriptedLLM(["[warm] Sure. [sorry] I can not do that."]), tts=tts)
    session.user_text("can you?")
    _, events, _ = drive(session, silence(5.0))
    said = [e for e in events if e["type"] == "say"]
    assert [e["text"] for e in said] == ["Sure.", "I can not do that."]            # shown without tags
    assert tts.said == ["Sure.", "I can not do that."]                             # spoken without tags
    assert [e["emotion"] for e in said] == ["warm", "sorry"] and said[0]["tone_from"] == "tag"
    assert [d.emotion for d in avatar.directed] == ["warm", "sorry"]               # the model gets it ahead…
    assert [d.emotion for d in avatar.performed] == ["warm", "sorry"]              # …the display when it starts
    assert session.history[-1]["content"] == "[warm] Sure. [sorry] I can not do that."   # the model sees its own tags


def test_untagged_reply_gets_its_tone_from_the_words():
    session, avatar = make(llm=ScriptedLLM(["Sorry, that failed. Thanks for waiting!"]))
    session.user_text("well?")
    _, events, _ = drive(session, silence(5.0))
    said = [e for e in events if e["type"] == "say"]
    assert said[0]["emotion"] == "sorry" and said[0]["tone_from"] == "rules"
    assert said[1]["emotion"] in ("warm", "happy", "excited")


# ── registry ─────────────────────────────────────────────────────────────────
def test_registry_lists_the_builtin_engine_with_its_licence():
    assert "wav2lip_stream" in live_registry.names()
    info = live_registry.get("wav2lip_stream").info()
    assert info["commercial_ok"] is False and "LRS2" in info["license"]
    assert info["lookahead_ms"] == 200 and info["own_motion"] is False
    with pytest.raises(KeyError):
        live_registry.get("nope")


def test_generative_engines_are_listed_but_honestly_unavailable():
    for name in ("flashhead", "ditto"):
        engine = live_registry.get(name)
        assert not engine.is_available() and engine.own_motion
        with pytest.raises(RuntimeError, match="not available"):
            engine.open("portrait.png")


# ── presence (head motion + blinks) ──────────────────────────────────────────
def test_presence_moves_the_head_and_leaves_the_background_alone():
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip("OpenCV build without Haar cascades")
    from app.live.presence import Presence

    img = cv2.imread(str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") \
        .detectMultiScale(gray, 1.1, 5)
    if not len(faces):
        pytest.skip("no face found by the Haar detector")
    rect = tuple(int(v) for v in max(faces, key=lambda r: r[2] * r[3]))
    p = Presence(img, rect)
    frames = [p.render(img, mode="speaking" if 20 <= i < 50 else "idle", energy=0.6) for i in range(75)]
    diffs = [float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) for a, b in zip(frames, frames[1:])]
    assert max(diffs) > 0.02                                # it moves…
    assert max(diffs) < 6.0                                 # …without jumping, also when the mode changes
    corners = np.zeros(img.shape[:2], bool)
    corners[:12, :12] = corners[:12, -12:] = True
    assert all(np.array_equal(f[corners], img[corners]) for f in frames)   # background is the source pixels


def _portrait(cv2, side=384):
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip("OpenCV build without Haar cascades")
    img = cv2.imread(str(ROOT / "notebook_assets" / "avatars" / "professional.png"))
    img = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") \
        .detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5)
    if not len(faces):
        pytest.skip("no face found by the Haar detector")
    return img, tuple(int(v) for v in max(faces, key=lambda r: r[2] * r[3]))


def test_the_body_breathes_and_both_eyes_blink_alike():
    cv2 = pytest.importorskip("cv2")
    from app.live.presence import Presence, PresenceConfig

    img, rect = _portrait(cv2)
    x, y, w, h = rect
    p = Presence(img, rect)
    if len(p._eyes) != 2:
        pytest.skip("eyes not found on the reduced portrait")
    assert p._eyes[0][2:] == p._eyes[1][2:]                 # same aperture: a blink cannot be a wink
    frames = [p.render(img) for _ in range(100)]            # 4 s idle: about one breath
    chest = (slice(min(img.shape[0] - 8, y + int(1.5 * h)), img.shape[0]), slice(x, x + w))
    moved = max(float(np.abs(f[chest].astype(np.int16) - img[chest].astype(np.int16)).mean()) for f in frames)
    assert moved > 0.3                                      # shoulders and chest are not a still photograph

    still = PresenceConfig(sway_x=0, sway_y=0, rot_deg=0, breathe_lift=0, breathe_scale=0, motion=0, glance_every=1e9)
    q = Presence(img, rect, config=still)
    q._next_blink, q._next_glance = 0.0, 1e9
    open_eyes, shut = q.render(img), q.render(img)          # second frame of a blink: lids down
    change = []
    for cx, cy, hw, hh in q._eyes:
        box = (slice(int(cy - hh), int(cy + hh) + 1), slice(int(cx - hw), int(cx + hw) + 1))
        change.append(float(np.abs(shut[box].astype(np.int16) - open_eyes[box].astype(np.int16)).mean()))
    assert min(change) > 2.0 and max(change) < 2.2 * min(change)


def test_a_sentence_moves_the_head_more_than_idling_and_without_a_jump():
    cv2 = pytest.importorskip("cv2")
    from app.live.direction import direct
    from app.live.presence import Presence

    img, rect = _portrait(cv2)
    d = direct("No, I'm sorry, I really can not do that today.")

    def travel(perform):
        p = Presence(img, rect)
        rows = []
        for i in range(150):
            if perform and i == 25:
                p.perform(d)
            talking = perform and 25 <= i < 25 + int(d.duration * 25)
            p.pose("speaking" if talking else "idle", 0.5 if talking else 0.0)
            rows.append([p.last["dx"], p.last["dy"], p.last["deg"], p.last["yaw"]])
        return np.array(rows)

    idle, spoken = travel(False), travel(True)
    assert np.ptp(spoken[:, 2]) > 1.5 * np.ptp(idle[:, 2])   # the head re-sets as the point is made
    assert np.ptp(spoken[:, 3]) > 0.5                        # "not": a shake is a turn of the head
    assert np.abs(np.diff(spoken[:, 0])).max() < 0.012 * rect[2]   # eased: under ~1 % of the face per frame
    assert np.abs(np.diff(spoken[:, 2])).max() < 0.5         # degrees per frame


# ── the WebSocket server ─────────────────────────────────────────────────────
@pytest.fixture()
def client(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.live import server

    def fake_open(engine_name, portrait, voice, motion_scope="face", commercial=False):
        if motion_scope != "face" or commercial:           # the real selection decides; only the models are faked
            live_registry.select(engine_name, motion_scope=motion_scope, commercial=commercial)
        session, _ = make(llm=EchoLLM())
        return session, live_registry.get("wav2lip_stream"), ["test providers"]

    monkeypatch.setattr(server, "_open_session", fake_open)
    monkeypatch.delenv("LIVE_TOKEN", raising=False)
    monkeypatch.delenv("LIVE_GREETING", raising=False)
    return TestClient(server.create_app()), server


def test_server_config_page_and_portrait_allowlist(client):
    http, _ = client
    cfg = http.get("/live/config").json()
    assert "professional" in cfg["portraits"] and cfg["auth_required"] is False
    assert any(e["name"] == "wav2lip_stream" for e in cfg["engines"])
    assert "<canvas" in http.get("/live").text
    assert http.get("/live/portraits/professional").status_code == 200
    assert http.get("/live/portraits/..%2F..%2Fpyproject").status_code == 404
    assert http.get("/live/portraits/nope").status_code == 404


def test_socket_answers_each_40ms_of_microphone_with_one_frame(client):
    pytest.importorskip("cv2")
    http, _ = client
    with http.websocket_connect("/live/ws?portrait=professional") as ws:
        assert json.loads(ws.receive_text())["type"] == "loading"
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "ready" and ready["fps"] == 25 and ready["notes"] == ["test providers"]
        ws.send_text(json.dumps({"type": "text", "text": "hi"}))
        said, frames, voiced = [], 0, 0
        chunk = (silence(0.04) * 32767).astype("<i2").tobytes()
        for _ in range(60):
            ws.send_bytes(chunk)
        while frames < 60:
            msg = ws.receive()
            if msg.get("text"):
                ev = json.loads(msg["text"])
                said += [ev["text"]] if ev["type"] == "say" else []
            else:
                data = msg["bytes"]
                assert data[0] == 1
                n = struct.unpack("<I", data[1:5])[0]
                assert data[5:7] == b"\xff\xd8"             # a JPEG
                assert len(data) - 5 - n in (0, OUT_PER_FRAME * 2)
                frames += 1
                voiced += len(data) - 5 - n > 0
        assert said == ["You said: hi"] and voiced > 0


def test_socket_refuses_unknown_portrait_engine_and_bad_token(client, monkeypatch):
    http, _ = client

    def refusal(url):
        with http.websocket_connect(url) as ws:
            return json.loads(ws.receive_text())["message"]

    assert "unknown portrait" in refusal("/live/ws?portrait=..%2Fsecrets")
    assert "unknown live engine" in refusal("/live/ws?portrait=professional&engine=nope")
    monkeypatch.setenv("LIVE_TOKEN", "s3cret")
    assert "token" in refusal("/live/ws?portrait=professional")
    assert "token" in refusal("/live/ws?portrait=professional&token=wrong")
    with http.websocket_connect("/live/ws?portrait=professional&token=s3cret") as ws:
        assert json.loads(ws.receive_text())["type"] == "loading"


# ── frame contract and trace (handoff Phase 0) ───────────────────────────────
class ShortAvatar(FakeAvatar):
    """Drops the last three frames of every sentence."""

    def feed(self, pcm16k, final=False, direction=None):
        frames = list(super().feed(pcm16k, final, direction))
        yield from frames[:-3]


class LongAvatar(FakeAvatar):
    def feed(self, pcm16k, final=False, direction=None):
        frames = list(super().feed(pcm16k, final, direction))
        yield from frames
        yield StreamFrame(frames[-1].image, len(frames), 0.5)


class ShuffledAvatar(FakeAvatar):
    """Right number of frames, wrong order: the mouth would not match the voice."""

    def feed(self, pcm16k, final=False, direction=None):
        frames = list(super().feed(pcm16k, final, direction))
        frames[2], frames[3] = frames[3], frames[2]
        yield from frames


def faulty(avatar_cls):
    session = LiveSession(avatar_cls(), threaded=False, asr=FakeASR(), tts=FakeTTS(), trace=True,
                          llm=ScriptedLLM(["It is noon. Anything else?"]))
    session.say("It is noon. Anything else?")
    _, events, voiced = drive(session, silence(4.0))
    return session, events, voiced


@pytest.mark.parametrize("avatar_cls, words", [
    (ShortAvatar, "frames of audio"), (LongAvatar, "more than"), (ShuffledAvatar, "where frame 2")])
def test_an_engine_that_breaks_the_frame_contract_is_an_error_not_a_quiet_end(avatar_cls, words):
    session, events, voiced = faulty(avatar_cls)
    errors = [e["message"] for e in events if e["type"] == "error"]
    assert len(errors) == 1 and words in errors[0]
    turn = session.metrics[-1]
    assert turn["error"] == errors[0]
    assert turn["sentences"] == 1                           # the reply stopped at the faulty sentence
    assert session.state == "listening"
    render = [r for r in session.trace if r["kind"] == "render"]
    assert len(render) == 1 and render[0]["complete"] is False and render[0]["error"] == errors[0]
    # a frame is never shown against audio it was not made for
    shown = [r["frame"] for r in session.trace if r["kind"] == "present" and r["voiced"]]
    assert shown == list(range(len(shown))) and len(shown) == voiced <= render[0]["frames_expected"]


def test_trace_accounts_for_every_frame_shown():
    session, _ = make(trace=True)
    n1, _, v1 = drive(session, np.concatenate([silence(0.6), speech(1.0), silence(1.0)]))
    n2, _, v2 = drive(session, silence(4.0))
    kinds = [r["kind"] for r in session.trace]
    for kind in ("turn_start", "asr", "llm_first_token", "tts", "render", "present", "turn_end"):
        assert kind in kinds, kind
    assert all(a["t"] <= b["t"] for a, b in zip(session.trace, session.trace[1:]))   # one monotonic clock

    shown = [r for r in session.trace if r["kind"] == "present"]
    assert [r["out_frame"] for r in shown] == list(range(n1 + n2))                   # one record per output frame
    assert all(r["out_sample"] == r["out_frame"] * OUT_PER_FRAME for r in shown)
    assert shown[-1]["mic_sample"] == (n1 + n2) * SAMPLES_PER_FRAME
    spoken = [(r["sentence"], r["frame"]) for r in shown if r["voiced"]]
    renders = [r for r in session.trace if r["kind"] == "render"]
    assert spoken == [(r["sentence"], k) for r in renders for k in range(r["frames"])]
    assert all(r["queue_ms"] is not None and r["queue_ms"] >= 0 for r in shown if r["voiced"])
    assert all(r["frame"] is None and r["sentence"] is None for r in shown if not r["voiced"])

    assert [r["cold"] for r in renders] == [True, False]
    assert all(r["complete"] and r["frames"] == r["frames_expected"] for r in renders)
    assert all(r["first_frame_ms"] <= r["last_frame_ms"] for r in renders)
    voices = [r for r in session.trace if r["kind"] == "tts"]
    assert len(voices) == len(renders) == 2
    assert all(-(-v["samples"] // OUT_PER_FRAME) == r["frames_expected"] for v, r in zip(voices, renders))

    turn = session.metrics[-1]
    assert turn["frames"] == turn["frames_rendered"] == turn["frames_expected"] == v1 + v2
    assert turn["voice_samples"] == (v1 + v2) * OUT_PER_FRAME and turn["cold"] is True
    assert turn["epoch"] == renders[0]["epoch"] and "error" not in turn


def test_trace_marks_barge_in_and_is_off_by_default():
    session, _ = make(llm=ScriptedLLM(["One. Two. Three. Four. Five. Six. Seven. Eight.", "Okay."]), trace=True)
    drive(session, np.concatenate([silence(0.6), speech(1.0), silence(1.2)]))
    heard = session._mic_samples
    drive(session, np.concatenate([speech(1.0), silence(1.0)]))
    barge = [r for r in session.trace if r["kind"] == "barge_in"]
    assert len(barge) == 1 and 0 < barge[0]["mic_sample"] - heard <= SAMPLE_RATE // 2   # noticed within 0.5 s
    ends = [r for r in session.trace if r["kind"] == "turn_end"]
    assert ends[0]["interrupted"] is True
    after = [r for r in session.trace if r["kind"] == "present" and r["out_frame"] >= barge[0]["out_frame"]
             and r["epoch"] == barge[0]["epoch"]]
    assert not any(r["voiced"] for r in after)              # nothing of the old reply plays after it

    quiet, _ = make()
    drive(quiet, np.concatenate([silence(0.6), speech(1.0), silence(3.0)]))
    assert quiet.trace == [] and quiet.metrics[-1]["frames"] > 0


def record(session, pcm, mic, voice):
    """drive(), keeping what went in and what came out — as scripts/live_demo.py does."""
    for k in range(0, len(pcm) - SAMPLES_PER_FRAME + 1, SAMPLES_PER_FRAME):
        tick = session.step(pcm[k:k + SAMPLES_PER_FRAME])
        mic.append(pcm[k:k + SAMPLES_PER_FRAME])
        voice.append(tick.audio if tick.audio is not None else np.zeros(OUT_PER_FRAME, np.float32))


def test_trace_export_keeps_the_voices_apart_and_sums_up_the_latencies(tmp_path):
    import wave

    from app.live import trace as tracing

    session, _ = make(trace=True)
    mic, voice = [], []
    record(session, np.concatenate([silence(0.6), speech(1.0), silence(5.0)]), mic, voice)
    said = [{"kind": "user", "text": "what time is it", "start_sample": int(0.6 * SAMPLE_RATE),
             "end_sample": int(1.6 * SAMPLE_RATE)}]
    doc = tracing.export(tmp_path, session, mic=np.concatenate(mic), voice=np.concatenate(voice), out_rate=OUT_RATE,
                         segments=said, run={"engine": "fake", "fixture": None})
    frames = len(mic)
    for name, rate, per in (("user.wav", SAMPLE_RATE, SAMPLES_PER_FRAME), ("avatar.wav", OUT_RATE, OUT_PER_FRAME),
                            ("mixed.wav", OUT_RATE, OUT_PER_FRAME)):
        with wave.open(str(tmp_path / name)) as f:
            assert (f.getframerate(), f.getnchannels(), f.getnframes()) == (rate, 1, frames * per), name
        assert len(doc["files"][name]["sha256"]) == 64
    with wave.open(str(tmp_path / "user.wav")) as f:        # the user's file holds the user…
        user = np.frombuffer(f.readframes(f.getnframes()), "<i2")
    with wave.open(str(tmp_path / "avatar.wav")) as f:      # …the avatar's only the avatar
        own = np.frombuffer(f.readframes(f.getnframes()), "<i2")
    assert np.abs(user[int(0.7 * SAMPLE_RATE):int(1.5 * SAMPLE_RATE)]).max() > 4000
    assert np.abs(own[:int(1.6 * OUT_RATE)]).max() == 0 and np.abs(own).max() > 4000

    s = doc["summary"]
    turn = session.metrics[-1]
    assert s["frames_shown"] == frames and s["frames_spoken"] == turn["frames"] > 0
    assert s["frames_paired_with_their_audio"] is True and s["sentences_incomplete"] == 0 and s["errors"] == []
    assert s["stalled_mid_sentence"] == 0 and s["barge_ins"] == 0 and s["barge_in_to_silence_ms"] is None
    assert s["audio_to_first_frame_ms"]["cold"] is not None and s["audio_to_first_frame_ms"]["warm"]["n"] == 1
    assert s["render_fps_warm"] > 0
    # heard after the end-of-turn wait, counted in microphone time from the last sample the user spoke
    assert session.turn.cfg.end_ms - 80 <= s["end_of_speech_to_reply_each_ms"][0] <= session.turn.cfg.end_ms + 400
    assert doc["clock"] == {"fps": 25, "mic_rate": 16000, "mic_samples_per_frame": 640, "out_rate": 24000,
                            "out_samples_per_frame": 960}
    assert doc["hardware"]["cpu_cores"] and doc["engine"] == "fake" and doc["trace_records_dropped"] == 0

    back = tracing.load(tmp_path)
    assert sum(back["voiced"]) == turn["frames"] and len(back["voiced"]) == frames
    assert len(back["sentence_starts"]) == 2 and back["run"]["summary"] == s
    assert tracing.summarise(session.trace)["end_of_speech_to_reply_ms"] is None   # not known without the user's times


def test_trace_summary_times_an_interruption_and_finds_no_stale_frames():
    from app.live import trace as tracing

    session, _ = make(llm=ScriptedLLM(["One. Two. Three. Four. Five. Six. Seven. Eight.", "Okay."]), trace=True)
    mic, voice = [], []
    record(session, np.concatenate([silence(0.6), speech(1.0), silence(1.2)]), mic, voice)
    begin = len(mic) * SAMPLES_PER_FRAME
    record(session, np.concatenate([speech(1.0), silence(3.0)]), mic, voice)
    said = [{"kind": "user", "start_sample": int(0.6 * SAMPLE_RATE), "end_sample": int(1.6 * SAMPLE_RATE)},
            {"kind": "barge_in", "start_sample": begin, "end_sample": begin + SAMPLE_RATE}]
    s = tracing.summarise(session.trace, said)
    assert s["barge_ins"] == 1 and s["stale_frames_after_barge_in"] == 0
    assert 0 < s["barge_in_to_silence_ms"]["max"] <= 500
    assert len(s["end_of_speech_to_reply_each_ms"]) == 2            # the first question and the interruption
    # a sentence cut off by the user is not an engine fault
    assert s["frames_paired_with_their_audio"] is True


def test_frozen_voice_returns_the_same_samples_and_says_which(tmp_path):
    from app.live.providers import FrozenTTS

    calls = []

    class Voice:
        def synthesize_timed(self, text):
            calls.append(text)
            return np.full(100, 0.01 * len(calls), np.float32), [(0.0, 0.1, text.split()[0])]

    first = FrozenTTS(tmp_path, "v", make=Voice)
    a, words = first.synthesize_timed("Hello there.")
    again = FrozenTTS(tmp_path, "v", make=Voice)             # a later run, another engine
    b, words_b = again.synthesize_timed("Hello there.")
    assert calls == ["Hello there."] and np.array_equal(a, b) and words == words_b == [(0.0, 0.1, "Hello")]
    assert first.used["Hello there."]["from_cache"] is False and again.used["Hello there."]["from_cache"] is True
    assert first.used["Hello there."]["sha256"] == again.used["Hello there."]["sha256"]
    other = FrozenTTS(tmp_path, "another voice", make=Voice)
    other.synthesize("Hello there.")
    assert len(calls) == 2                                    # a different voice is different audio


def test_fixtures_cover_what_the_handoff_asks_for_and_name_what_is_missing():
    from app.live import fixtures

    assert {"natural15", "long60", "listen_only", "barge_in"} <= set(fixtures.TURNS)
    for name in fixtures.TURNS:
        said = fixtures.lines(name)
        assert said["user"] and said["avatar"] and not any("[" in s for s in said["avatar"]), name
    natural = " ".join(fixtures.lines("natural15")["avatar"]).lower()
    assert all(w in natural for w in ("maybe", "button", "patient", "hmm", "a bit"))   # m, b, p and quiet words
    assert len(" ".join(fixtures.lines("long60")["avatar"]).split()) > 140             # about a minute at speaking pace
    assert fixtures.turn("barge_in")["barge_in"] and len(fixtures.lines("barge_in")["user"]) == 2
    for name, p in fixtures.PORTRAITS.items():
        assert fixtures.portrait(name).exists() and p["hands_visible"] is False, name
    assert "waist_up_presenter" in fixtures.MISSING                 # said, not substituted
    with pytest.raises(KeyError):
        fixtures.turn("nope")


# ── what an engine can do, and strict selection (handoff: capabilities, licence) ──
def test_engines_state_what_their_model_generates():
    info = {e["name"]: e for e in live_registry.info_all()}
    lips = info["wav2lip_stream"]
    assert lips["motion_scope"] == "face" and lips["inputs"] == ["portrait"] and lips["native_size"] == 96
    assert lips["measured"] is None                            # nothing is claimed that was not measured
    for name in ("flashhead", "ditto"):
        assert info[name]["motion_scope"] == "head" and info[name]["available"] is False
        assert "bake-off" in info[name]["readiness"]            # pending, and it says why
    assert not any(e["motion_scope"] == "upper_body" for e in info.values())


def test_selection_never_answers_a_request_with_a_lesser_engine():
    from app.live.contract import LiveRegistry, StreamingEngine

    reg = LiveRegistry()
    opened = lambda portrait, **opts: FakeAvatar()             # noqa: E731
    reg.register(StreamingEngine("lips", "mouth on a photo", False, opened, lambda: True, license_key="musetalk"))
    reg.register(StreamingEngine("head", "generated head", True, opened, lambda: True, license_key="ditto",
                                 motion_scope="head"))
    reg.register(StreamingEngine("body", "reference-video body", True, opened, lambda: True,
                                 license_key="not-in-the-licence-table", motion_scope="upper_body",
                                 inputs=("reference_video",)))
    reg.register(StreamingEngine("later", "not installed", True, opened, lambda: False, motion_scope="upper_body",
                                 note="weights not downloaded"))

    assert reg.select().name == "lips" and reg.select(commercial=True).name == "lips"
    assert reg.select(motion_scope="head").name == "head"
    assert reg.select(motion_scope="upper_body", input_type="reference_video").name == "body"
    assert reg.select("head", motion_scope="face").name == "head"   # more than asked is fine

    with pytest.raises(RuntimeError) as none:                  # an upper body from a single photograph: nobody
        reg.select(motion_scope="upper_body")
    said = str(none.value)
    assert "lips: its model generates the face only" in said and "head: its model generates the head only" in said
    assert "body: it is opened on a reference video, not a portrait" in said
    assert "later: not available here (weights not downloaded)" in said

    with pytest.raises(RuntimeError, match="not cleared for commercial use"):
        reg.select(motion_scope="head", commercial=True)        # a research-only licence
    with pytest.raises(RuntimeError, match=r"not cleared for commercial use \(unknown\)"):
        reg.select(motion_scope="upper_body", input_type="reference_video", commercial=True)   # unknown = no
    with pytest.raises(RuntimeError, match="face only"):
        reg.select("lips", motion_scope="upper_body")           # naming the engine does not get round it
    with pytest.raises(ValueError):
        reg.select(motion_scope="whole_body")
    with pytest.raises(KeyError):
        reg.select("nope")


def test_socket_refuses_a_body_or_a_licence_no_engine_has(client, monkeypatch):
    http, _ = client

    def refusal(url):
        with http.websocket_connect(url) as ws:
            first = json.loads(ws.receive_text())
            return (json.loads(ws.receive_text()) if first["type"] == "loading" else first)["message"]

    body = refusal("/live/ws?portrait=professional&scope=upper_body")
    assert "No live engine can provide upper body motion" in body and "wav2lip_stream" in body
    assert "commercial use" in refusal("/live/ws?portrait=professional&commercial=1")
    assert "unknown motion scope" in refusal("/live/ws?portrait=professional&scope=legs")
    monkeypatch.setenv("LIVE_MOTION_SCOPE", "upper_body")       # the deployment's floor cannot be lowered by a client
    assert "upper body" in refusal("/live/ws?portrait=professional&scope=face")
    monkeypatch.delenv("LIVE_MOTION_SCOPE")
    monkeypatch.setenv("LIVE_COMMERCIAL", "1")
    assert "commercial use" in refusal("/live/ws?portrait=professional")
    assert http.get("/live/config").json()["commercial"] is True
