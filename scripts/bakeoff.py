#!/usr/bin/env python3
"""
scripts/bakeoff.py — engine bake-off on the temporary Colab GPU server.

Renders a FIXED test set (portraits × clips) with each candidate engine on the
Colab GPU, downloads every video, and writes one comparison report:

    <out-dir>/report.md      table per clip: time, VRAM, motion, lip/audio, sharpness …
    <out-dir>/report.json    everything, machine-readable
    <out-dir>/<portrait>__<clip>__<candidate>.mp4   ← watch these; metrics are proxies

Candidates (default): the new-engine candidates against what ships today.
    echomimic3_flash        the proposed single-stage engine (colab/bakeoff_run.py)
    flashhead_lite          SoulX-FlashHead Lite — streaming candidate for the live avatar
                            (research / non-commercial weights)
    ditto                   Ditto — streaming candidate for the live avatar
                            (bundled detectors are non-commercial)
    engine:wav2lip_fast     today's default on the ZeroGPU Space
    engine:fullface         today's "natural" variant (head warp + blink overlay)
    engine:musetalk         today's premium pipeline (skipped if not installed)
Opt-in:  --candidates …,flashhead_pro   SoulX-FlashHead Pro, the Apache-2.0 variant
                                        (6.5 GB more weights, slower than Lite)

Only the server's allowlisted endpoints are used (/ping /health /engines
/git/pull /setup /upload /bakeoff/run /jobs /artifact /logs). Pure stdlib, so it
runs on Windows/macOS/Linux without the repo's ML dependencies.

Prereqs: the Colab notebook is running and both values it printed are exported:
    COLAB_GPU_URL    COLAB_GPU_TOKEN

Typical first run (the branch must be pushed so Colab can pull it):
    python scripts/bakeoff.py --branch <branch> --setup
Re-run / resume (finished pairs are skipped):
    python scripts/bakeoff.py
Quick smoke test (one portrait, the short clip only):
    python scripts/bakeoff.py --portraits professional.png --clips short
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# ── fixed test set ───────────────────────────────────────────────────────────
# Bundled portraits (notebook_assets/avatars on the server): closed mouth +
# glasses, neutral, and a smiling face with teeth and other faces behind it.
PORTRAITS = ["professional.png", "educator.png", "creator.png"]

CLIPS = {
    # One generation window. Pure quality check.
    "short": {
        "text": "Hello! Welcome to the avatar renderer.",
    },
    # Bilabials (p, b, m) need the lips to CLOSE — the classic lip-sync failure.
    "medium": {
        "text": ("Peter Piper picked a peck of pickled peppers. "
                 "My mother makes marvellous blueberry muffins every Monday morning. "
                 "Five fine vases wobbled before we moved them."),
    },
    # ~60 s with pauses: identity drift, window seams, mouth at rest in silence.
    "long60": {
        "text": ("Good morning, and thank you for joining this short product update. "
                 "Over the next minute I will walk you through three changes. "
                 "First, we rebuilt the way a portrait becomes a moving face. "
                 "Instead of pasting a small mouth onto a still photo, one model now "
                 "generates the head, the eyes and the lips together. ... "
                 "Second, long recordings are produced in overlapping pieces, so the "
                 "face you see at the end is the same face you saw at the start. "
                 "Please watch the hair, the glasses and the background while I speak. ... "
                 "Third, every finished video is checked before it is delivered. "
                 "We measure whether the lips follow the voice, whether the face is still "
                 "recognisable, and whether the picture stays sharp. "
                 "If a check fails, you get an honest error instead of a worse video. ... "
                 "That is everything for today. Maybe pause here, breathe, and think about "
                 "what you would like to try first. Thank you for listening, and goodbye."),
        "portraits": "first",   # long clips are expensive: first portrait only
    },
}

DEFAULT_CANDIDATES = ["echomimic3_flash", "flashhead_lite", "ditto",
                      "engine:wav2lip_fast", "engine:fullface", "engine:musetalk"]
SETUP_FOR = {"echomimic3_flash": "echomimic3", "flashhead_lite": "flashhead",
             "flashhead_pro": "flashhead_pro", "ditto": "ditto", "engine:musetalk": "musetalk",
             "engine:latentsync": "latentsync", "engine:diff2lip": "diff2lip"}
UA = "avatar-bakeoff/1.0"
# What each candidate may be used for (app/compliance.py is the source of truth
# for production engines; these are the bake-off-only models).
LICENSE_NOTES = {
    "echomimic3_flash": "Apache-2.0 (code and weights, per upstream)",
    "flashhead_lite": "code Apache-2.0; Lite needs the LTX-Video 0.9 VAE — research / non-commercial only",
    "flashhead_pro": "Apache-2.0 (code, Pro weights, Wan 2.1 VAE)",
    "ditto": "code Apache-2.0; the model repo bundles InsightFace detectors — non-commercial research only",
    "engine:wav2lip_fast": "Wav2Lip weights trained on LRS2 — research / personal only",
    "engine:fullface": "Wav2Lip weights trained on LRS2 — research / personal only",
    "engine:musetalk": "MIT",
}


# ── HTTP client (allowlisted endpoints only) ─────────────────────────────────
class Colab:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.token = token

    def _open(self, method: str, path: str, body=None, headers=None, timeout=60, retries=4):
        hdr = {"X-Colab-Token": self.token, "User-Agent": UA, **(headers or {})}
        last = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(self.url + path, data=body, method=method, headers=hdr)
                return urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                if exc.code < 500:           # our request is wrong — retrying will not help
                    raise RuntimeError(f"{method} {path} → HTTP {exc.code}: {detail}") from None
                last = f"HTTP {exc.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = str(exc)
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"{method} {path} failed after {retries} tries ({last}). "
                           "The tunnel may have dropped — re-run the notebook's tunnel cell "
                           "and re-export COLAB_GPU_URL / COLAB_GPU_TOKEN.")

    def get(self, path: str, **kw):
        with self._open("GET", path, **kw) as r:
            return json.loads(r.read().decode("utf-8"))

    def post(self, path: str, payload: dict):
        with self._open("POST", path, body=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"}) as r:
            return json.loads(r.read().decode("utf-8"))

    def upload(self, local: Path, remote_name: str) -> str:
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                f"filename=\"{remote_name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                ).encode() + local.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        with self._open("POST", "/upload", body=body, timeout=300,
                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}) as r:
            return json.loads(r.read().decode("utf-8"))["name"]

    def download(self, path: str, dest: Path):
        with self._open("GET", path, timeout=600) as r:
            dest.write_bytes(r.read())

    def wait(self, job_id: str, timeout_s: int, label: str = "") -> dict:
        t0 = last_print = time.time()
        while True:
            job = self.get(f"/jobs/{job_id}")
            if job.get("status") != "running":
                return job
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"timed out after {timeout_s}s waiting for job {job_id}")
            if time.time() - last_print > 60:
                last_print = time.time()
                print(f"    … {label} running, {int(time.time() - t0)}s", flush=True)
            time.sleep(5)


# ── helpers ──────────────────────────────────────────────────────────────────
def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def load_clips(path: str | None) -> dict:
    """Default clips, or a JSON file {id: {"text": …} | {"audio": "local.wav"}}."""
    if not path:
        return CLIPS
    clips = json.loads(Path(path).read_text(encoding="utf-8"))
    for cid in clips:
        if not re.fullmatch(r"[a-z0-9_-]{1,40}", cid):
            raise SystemExit(f"clip id '{cid}' must match [a-z0-9_-]{{1,40}}")
    return clips


def conversation_table(rows: list) -> list:
    """Whole-clip checks from app/live/qa.py. `n/a` is "not measured", with the reason listed — not a pass."""
    show = lambda v: "n/a" if v is None else (f"**{v}**" if v == "fail" else str(v))  # noqa: E731
    md = ["Conversation checks (whole clip; speech taken from the audio the candidate was given):", "",
          "| portrait | candidate | lips | mouth activity | lip↔voice r | lag ms | head vs torso % | torso bends % | "
          "slides % | limb travel % | body | seam | sharpness last/first |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for r in rows:
        res = r.get("result") or {}
        c = res.get("conversation")
        if not c:
            if r["status"] == "ok":
                notes.append(f"- `{r['candidate']}` · {r['portrait']}: not measured — "
                             f"{res.get('conversation_error') or 'the server ran an older bakeoff_run.py'}")
            continue
        v = c.get("verdicts") or {}
        md.append("| " + " | ".join([
            r["portrait"], f"`{r['candidate']}`", show(v.get("lips")), show(c.get("mouth_activity_speech")),
            show(c.get("lip_audio_corr")), show(c.get("lip_audio_lag_ms")), show(c.get("head_vs_torso_pct")),
            show(c.get("torso_nonrigid_pct")), show(c.get("global_motion_pct")), show(c.get("limb_travel_pct")),
            show(v.get("body_articulation")), show(c.get("seam_jump_ratio")),
            show(c.get("sharpness_last_vs_first"))]) + " |")
        why = c.get("unavailable") or {}
        if why:
            notes.append(f"- `{r['candidate']}` · {r['portrait']}: not measured — "
                         + "; ".join(f"{k} ({reason})" for k, reason in sorted(why.items())))
    if len(md) == 4:
        md = md[:1] + ["", "none of the renders of this clip were measured."]
    return md + [""] + notes + ([""] if notes else [])


def write_report(out_dir: Path, rows: list, health: dict, args) -> None:
    (out_dir / "report.json").write_text(
        json.dumps({"health": health, "args": vars(args), "results": rows}, indent=2), encoding="utf-8")

    md = ["# Engine bake-off", "",
          f"GPU: {health.get('gpu')} ({health.get('vram_gb')} GB) · torch {health.get('torch')}", "",
          "Metrics are model-free proxies (see `colab/bakeoff_metrics.py`) — **watch the videos**; "
          "the numbers only rank obvious failures.", "",
          "- **time / RTF**: wall seconds and seconds of compute per second of video. "
          "EchoMimicV3 reloads its weights for every 3.2 s window with the stock script, "
          "so its time is an upper bound for a warm worker. SoulX-FlashHead loads and compiles "
          "its model in every run, and Ditto runs on its slower PyTorch backend, so their times "
          "are upper bounds too — short clips mostly measure start-up.",
          "- **upper-face motion**: ~0 means a frozen head.",
          "- **lip↔audio r**: correlation of mouth movement with the voice (not SyncNet).",
          "- **sharpness**: higher is sharper (face crop, 256 px).",
          "- **drift**: change of the face between the first and last second (lower is steadier).",
          "- **seam jump**: frame change at window boundaries ÷ typical change (1 = seamless).", ""]
    clip_ids = list(dict.fromkeys(r["clip"] for r in rows))
    for cid in clip_ids:
        md += [f"## Clip `{cid}`", "",
               "| portrait | candidate | status | time s | RTF | VRAM MiB | size@fps | face | "
               "upper motion | mouth motion | lip↔audio r (lag) | sharpness | drift | seam jump | video |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["clip"] == cid):
            res, m = r.get("result") or {}, (r.get("result") or {}).get("metrics") or {}
            size = f"{m.get('width')}×{m.get('height')}@{fmt(m.get('fps'), 0)}" if m else "—"
            lip = (f"{fmt(m.get('lip_audio_corr'))} ({m.get('lip_audio_lag_frames')})"
                   if m.get("lip_audio_corr") is not None else "—")
            status = "ok" if r["status"] == "ok" else f"**{r['status']}**"
            md.append("| " + " | ".join([
                r["portrait"], f"`{r['candidate']}`", status,
                fmt(res.get("seconds"), 0), fmt(res.get("realtime_factor"), 1),
                fmt(res.get("vram_peak_mib")), size, fmt(m.get("face_visible_ratio")),
                fmt(m.get("upper_face_motion")), fmt(m.get("mouth_motion")), lip,
                fmt(m.get("sharpness"), 0), fmt(m.get("identity_drift")),
                fmt(m.get("seam_jump_ratio")), r.get("video") or "—"]) + " |")
        md.append("")
        md += conversation_table([r for r in rows if r["clip"] == cid])
    problems = [r for r in rows if r["status"] != "ok"]
    if problems:
        md += ["## Failures and skips", ""]
        for r in problems:
            md.append(f"- `{r['candidate']}` · {r['portrait']} · {r['clip']} — **{r['status']}**: "
                      f"{(r.get('detail') or '').strip()[:600]}")
        md.append("")
    notes = []
    for r in rows:
        prov = ((((r.get("result") or {}).get("run") or {}).get("quality_report") or {})
                .get("provenance") or {})
        if prov.get("degraded"):
            notes.append(f"- `{r['candidate']}` · {r['portrait']} · {r['clip']}: {prov['degraded']}")
    if notes:
        md += ["## Engines that did not run as requested", ""] + notes + [""]
    used = list(dict.fromkeys(r["candidate"] for r in rows))
    md += ["## Licences", "", "A candidate can win the bake-off and still be unusable in a product:", ""]
    md += [f"- `{c}` — {LICENSE_NOTES.get(c, 'see app/compliance.py')}" for c in used] + [""]
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="bakeoff_out")
    ap.add_argument("--candidates", default=",".join(DEFAULT_CANDIDATES))
    ap.add_argument("--portraits", default=",".join(PORTRAITS),
                    help="bundled names (notebook_assets/avatars) and/or local image paths (uploaded)")
    ap.add_argument("--clips", default="", help="clip ids to run (default: all, long ones last)")
    ap.add_argument("--clips-file", default=None, help="JSON file replacing the built-in clips")
    ap.add_argument("--quality", default="high_quality",
                    help="tier for engine:<name> candidates (strict tiers fail honestly)")
    ap.add_argument("--voice", default="en-US-AriaNeural")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--window", type=int, default=81)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="trim every clip (0 = full)")
    ap.add_argument("--job-timeout", type=int, default=7200, help="seconds per render job")
    ap.add_argument("--branch", default=None, help="git pull this branch on the server first")
    ap.add_argument("--setup", action="store_true", help="install the candidates' repos + weights first")
    ap.add_argument("--force", action="store_true", help="re-run pairs that already have a result")
    args = ap.parse_args()

    url, token = os.environ.get("COLAB_GPU_URL"), os.environ.get("COLAB_GPU_TOKEN")
    if not url or not token:
        print("Set COLAB_GPU_URL and COLAB_GPU_TOKEN (printed by colab/Avatar_Renderer_GPU_Server.ipynb).",
              file=sys.stderr)
        return 2
    api = Colab(url, token)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = load_clips(args.clips_file)
    clip_ids = [c for c in args.clips.split(",") if c] or list(clips)
    unknown = [c for c in clip_ids if c not in clips]
    if unknown:
        print(f"unknown clip id(s): {unknown}; available: {list(clips)}", file=sys.stderr)
        return 2
    candidates = [c for c in args.candidates.split(",") if c]
    portraits = [p for p in args.portraits.split(",") if p]

    # 0) reachability
    try:
        ping = api.get("/ping", retries=2)
    except RuntimeError as exc:
        print(f"Colab server not reachable: {exc}", file=sys.stderr)
        return 2
    if ping.get("service") != "avatar-renderer-colab-gpu":
        print(f"unexpected /ping answer: {ping}", file=sys.stderr)
        return 2

    # 1) code + setup
    if args.branch:
        print(f"[colab] git pull {args.branch}")
        job = api.wait(api.post("/git/pull", {"branch": args.branch})["job_id"], 600, "git pull")
        if job["status"] != "done":
            print(job.get("log_tail", "")[-1500:], file=sys.stderr)
            return 1
        print("[colab] NOTE: if colab/colab_gpu_server.py changed, restart the notebook's "
              "server cell so the new endpoints are loaded.")
    health = api.get("/health")
    print(f"[colab] GPU: {health.get('gpu')} · {health.get('vram_gb')} GB · torch {health.get('torch')}")
    if not health.get("cuda"):
        print("[colab] WARNING: no CUDA device — GPU candidates will fail.")
    if args.setup:
        engines = sorted({SETUP_FOR[c] for c in candidates if c in SETUP_FOR})
        print(f"[colab] setup {engines} (first run downloads: echomimic3 ~25 GB, "
              "flashhead ~8 GB, flashhead_pro +6.5 GB, ditto ~2.3 GB)")
        job = api.wait(api.post("/setup", {"engines": engines})["job_id"], 5700, "setup")
        print(job.get("log_tail", "")[-2500:])
        if job["status"] != "done":
            return 1

    available = set(api.get("/engines").get("available", []))

    # 2) inputs: bundled portraits by name, local files uploaded once
    portrait_refs = []
    for p in portraits:
        local = Path(p)
        if local.is_file():
            name = api.upload(local, f"bakeoff_{slug(local.stem)}{local.suffix.lower()}")
            portrait_refs.append((slug(local.stem), {"image_path": name}))
        else:
            portrait_refs.append((slug(Path(p).stem), {"portrait": p}))
    clip_audio = {}
    for cid in clip_ids:
        audio = clips[cid].get("audio")
        if audio:
            a = Path(audio)
            clip_audio[cid] = api.upload(a, f"bakeoff_{cid}{a.suffix.lower()}")

    # 3) matrix — short clips for every candidate first, expensive ones last
    order = sorted(clip_ids, key=lambda c: len(clips[c].get("text", "")) if "text" in clips[c] else 10**6)
    rows = []
    for cid in order:
        spec = clips[cid]
        refs = portrait_refs[:1] if spec.get("portraits") == "first" else portrait_refs
        for pname, pref in refs:
            for cand in candidates:
                row = {"portrait": pname, "clip": cid, "candidate": cand, "status": "pending",
                       "detail": None, "result": None, "video": None}
                rows.append(row)
                stem = f"{pname}__{cid}__{slug(cand)}"
                video, sidecar = out_dir / f"{stem}.mp4", out_dir / f"{stem}.json"
                tag = f"{cand} · {pname} · {cid}"

                if sidecar.exists() and not args.force:
                    row["result"] = json.loads(sidecar.read_text(encoding="utf-8"))
                    row["status"] = "ok" if row["result"].get("ok") else "failed"
                    row["detail"] = row["result"].get("error")
                    row["video"] = video.name if video.exists() else None
                    print(f"[skip] {tag} (already done)")
                    continue
                if cand.startswith("engine:") and cand.split(":", 1)[1] not in available:
                    row["status"], row["detail"] = "skipped", "engine not available on the server (run --setup)"
                    print(f"[skip] {tag}: not available on the server")
                    continue

                payload = {"candidate": cand, "quality_mode": args.quality, "clip_id": cid,
                           "voice": args.voice, "max_seconds": args.max_seconds,
                           "window": args.window, "steps": args.steps, "size": args.size,
                           "seed": args.seed, "timeout_sec": args.job_timeout, **pref}
                if cid in clip_audio:
                    payload["audio_path"] = clip_audio[cid]
                else:
                    payload["text"] = spec["text"]

                print(f"[run ] {tag}", flush=True)
                try:
                    sub = api.post("/bakeoff/run", payload)
                    job = api.wait(sub["job_id"], args.job_timeout + 120, tag)
                    try:
                        text = api.get(f"/logs/{sub['expected_result']}", retries=2)["text"]
                        row["result"] = json.loads(text)
                        sidecar.write_text(json.dumps(row["result"], indent=2), encoding="utf-8")
                    except Exception:
                        row["result"] = None
                    if job["status"] == "done" and row["result"] and row["result"].get("ok"):
                        api.download(f"/artifact/{sub['expected_artifact']}", video)
                        row["status"], row["video"] = "ok", video.name
                        r, m = row["result"], row["result"].get("metrics") or {}
                        print(f"       ok  {r.get('seconds')}s  VRAM {r.get('vram_peak_mib')} MiB  "
                              f"upper-motion {m.get('upper_face_motion')}  lip r {m.get('lip_audio_corr')}")
                    else:
                        row["status"] = "failed"
                        # The runner's own error is the diagnosis; the log tail is
                        # the fallback when it died before writing a result.
                        row["detail"] = ((row["result"] or {}).get("error")
                                         or job.get("log_tail", "")[-1200:])
                        row["log_tail"] = job.get("log_tail", "")[-3000:]
                        print(f"       FAILED: {(row['detail'] or '').strip()[:600]}")
                except RuntimeError as exc:
                    row["status"], row["detail"] = "failed", str(exc)
                    print(f"       FAILED: {exc}")
                    if "/bakeoff/run → HTTP 404" in str(exc):
                        print("\nThe server has no /bakeoff/run endpoint: it is running code from "
                              "before this branch.\nPull the branch (--branch <name>), then RESTART "
                              "the notebook's server cell and run this again.", file=sys.stderr)
                        write_report(out_dir, rows, health, args)
                        return 3
                write_report(out_dir, rows, health, args)   # keep the report current

    write_report(out_dir, rows, health, args)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{ok}/{len(rows)} renders ok → {out_dir / 'report.md'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
