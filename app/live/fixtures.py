"""
fixtures.py — the fixed conversations every engine is judged on.

A comparison is only worth something if both sides were given the same thing:
the same portrait, the same words, the same samples. This file is that "same
thing" — the text and who says it. The audio is not stored in the repository;
it is synthesised once and then kept by `providers.FrozenTTS`, and every run
records the SHA-256 of the samples it used (see `scripts/live_demo.py
--fixture … --trace-dir …`), so two results can be shown to come from identical
PCM. To compare on another machine, copy the cache folder; do not regenerate.

    demo_roles    off-camera greeting and question, followed by the avatar's answer
    natural15     ~15 s reply: natural sentences with pauses, the lip closures
                  that lip-sync gets wrong (m, b, p) and quiet words
    long60        ~60 s reply: drift, seams, sustained throughput, underruns
    listen_only   the user talks for ~12 s; what matters is the avatar while it listens
    barge_in      the user interrupts a long answer

What is missing is listed in MISSING rather than quietly substituted.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "output" / "fixtures"          # gitignored

USER_VOICE = "en-US-AvaNeural"
AVATAR_VOICE = "en-US-AndrewNeural"

# Bundled portraits and what each one is for. All three are head-and-shoulders.
PORTRAITS = {
    "professional": {"file": "notebook_assets/avatars/professional.png", "framing": "head and shoulders",
                     "use": "professional headshot: glasses, neutral closed mouth, plain wall", "hands_visible": False},
    "educator": {"file": "notebook_assets/avatars/educator.png", "framing": "head and shoulders",
                 "use": "glasses, open smile, a busy background that shows any drift", "hands_visible": False},
    "creator": {"file": "notebook_assets/avatars/creator.png", "framing": "head and shoulders",
                "use": "expressive smile with teeth, no glasses, other faces in the background", "hands_visible": False},
}

MISSING = {
    "waist_up_presenter": "No waist-up photograph or reference video with visible hands is bundled, and one may "
                          "only be added with the consent of the person in it. Until then nothing measured here "
                          "says anything about arms, hands or a torso below the shoulders.",
}

TURNS = {
    "demo_roles": {
        "about": "one user turn including a pause after Hi, then a short answer and a follow-up",
        "user": "Hi! Can you tell me in a few words what you can help me with?",
        "reply": ("[warm] Sure. [neutral] I can answer questions, explain things, and help you get tasks done. "
                  "[curious] What would you like to start with?"),
        "end_ms": 1000,  # don't answer in the TTS pause between the greeting and the question
    },
    "natural15": {
        "about": "pauses, bilabials (m, b, p) and quiet words in a natural answer",
        "user": "Hi! I have never used this before. Where should I begin?",
        "reply": ("[warm] Sure, happy to help. "
                  "[neutral] Maybe begin with the basics: pick a portrait, press the big blue button, "
                  "and be patient for a moment. "
                  "[concerned] Hmm, if it seems a bit slow, well, that is probably the model warming up. "
                  "[curious] Which part would you like to see first?"),
    },
    "long60": {
        "about": "a minute of speech: stability, seams, throughput, underruns",
        "user": "Could you walk me through what changed in this release?",
        "reply": ("[warm] Good morning, and thank you for joining this short product update. "
                  "[neutral] Over the next minute I will walk you through three changes. "
                  "First, we rebuilt the way a portrait becomes a moving face. "
                  "Instead of pasting a small mouth onto a still photo, the picture is now performed as a whole. "
                  "Second, long answers are produced piece by piece, so the face you see at the end "
                  "is the same face you saw at the start. "
                  "[curious] Please watch the hair, the glasses and the background while I speak. "
                  "[neutral] Third, every recording is measured before anybody calls it good. "
                  "We check whether the lips follow the voice, whether the mouth rests while you talk, "
                  "and whether the picture stays sharp from the first second to the last. "
                  "[serious] If a check fails, you get an honest error instead of a worse video. "
                  "[neutral] Peter, Bob and Mary both proposed more improvements, but maybe that is a topic for another day. "
                  "[warm] That is everything for now. "
                  "Maybe pause here, breathe, and think about what you would like to try first. "
                  "[happy] Thank you for listening, and goodbye."),
    },
    "listen_only": {
        "about": "the avatar while the user talks: mouth at rest, attentive, no speech of its own",
        "user": ("So, let me explain what happened. Yesterday I tried to record a short welcome video for our "
                 "new customers, but my camera stopped working after a minute, and by the time I had fixed it, "
                 "the light was gone. That is why I am looking for another way to make it."),
        "reply": "[sorry] That sounds frustrating. [warm] Let's fix it together.",
    },
    "barge_in": {
        "about": "the user interrupts: how fast the old answer stops, and that none of it comes back",
        "user": "Can you explain how this works?",
        "reply": ("[neutral] Of course. First you choose a portrait. Then you allow the microphone. "
                  "After that you simply start talking, and I answer out loud. "
                  "There are a few more settings, but most people never need them. "
                  "I can go through each of them one by one if you like."),
        "barge_in": "Sorry, one more thing.",
        "barge_after_s": 1.5,
        "second_reply": "[warm] Of course. Go ahead.",
    },
}


def turn(name: str) -> dict:
    if name not in TURNS:
        raise KeyError(f"unknown fixture {name!r}; known: {', '.join(TURNS)}")
    return dict(TURNS[name], name=name)


def portrait(name: str) -> Path:
    """Path of a bundled portrait by fixture name, or of a file as given."""
    return ROOT / PORTRAITS[name]["file"] if name in PORTRAITS else Path(name)


def lines(name: str) -> dict:
    """The sentences of a fixture exactly as the session will ask the voice for them."""
    from .direction import split_tag
    from .session import sentences

    t = turn(name)
    spoken = lambda text: [s for s in (split_tag(p)[1] for p in sentences([text])) if s]  # noqa: E731
    return {"user": [t["user"]] + ([t["barge_in"]] if t.get("barge_in") else []),
            "avatar": spoken(t["reply"]) + (spoken(t["second_reply"]) if t.get("second_reply") else [])}


def prepare(names=None, cache=None, tries: int = 6) -> dict:
    """Synthesise (or find in the cache) every sentence of the fixtures; return their checksums.

    Run this once before timing anything: a recording should not be the first
    time the voice service is asked for a sentence. The service refuses now and
    then, so each sentence is tried a few times, further apart each time; what
    succeeded is kept, and running this again only asks for what is missing."""
    import time

    from .providers import FrozenTTS

    voices = {"user": FrozenTTS(cache or CACHE, USER_VOICE), "avatar": FrozenTTS(cache or CACHE, AVATAR_VOICE)}
    out = {}
    for name in names or list(TURNS):
        out[name] = {}
        for who, texts in lines(name).items():
            for text in texts:
                for attempt in range(tries):
                    try:
                        voices[who].synthesize_timed(text)
                        break
                    except RuntimeError:
                        if attempt == tries - 1:
                            raise
                        time.sleep(4.0 * (attempt + 1))
            out[name][who] = {t: voices[who].used[t] for t in texts}
    return out


if __name__ == "__main__":
    import json
    import sys

    done = prepare(sys.argv[1:] or None)
    (CACHE / "manifest.json").write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, who in done.items():
        n = sum(len(v) for v in who.values())
        secs = sum(u["samples"] for v in who.values() for u in v.values()) / 24000.0
        print(f"{name}: {n} sentences, {secs:.1f} s of audio")
    print(CACHE / "manifest.json")
