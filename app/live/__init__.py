"""
app.live — real-time conversational avatar (v0.2.0).

The offline renderers (app.render) turn finished audio into a finished file.
This package is the other shape of the product: a conversation. Audio arrives
while it is being produced, video has to leave at 25 fps, and the avatar has to
stay alive while it listens and thinks.

  contract.py   streaming-engine contract + registry (which model draws the face)
  presence.py   idle / listening / speaking head motion and blinks on a portrait
  wav2lip_stream.py  in-process streaming engine (runs today, CPU or GPU)
  turn.py       turn-taking: voice activity, end of turn, barge-in
  session.py    the loop: mic → ASR → LLM → TTS → avatar frames, with metrics
  providers.py  pluggable ASR / LLM / TTS
  server.py     WebSocket endpoint + browser page

See docs/LIVE_AVATAR.md.
"""

from .contract import StreamFrame, StreamSession, StreamingEngine, live_registry  # noqa: F401
