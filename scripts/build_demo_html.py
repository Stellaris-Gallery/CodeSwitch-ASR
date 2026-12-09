"""Turn demo_data.json (from scripts/export_demo_data.py) into ONE offline HTML file.

The audio is embedded (base64) and the page has no external links, so on stage you only
double-click the file: no GPU, no Python, no internet.

  uv run python scripts/build_demo_html.py --data outputs/demo/demo_data.json --out outputs/demo/CodeSwitch-ASR-Demo.html

Audio is only taken from the approved demo folder (--audio-dir, default recordings/demo/),
at the clip's path relative to that folder as recorded by the export. The same privacy check
as the export applies (resolved paths, symlinks, case-insensitive; recordings/ours/ is always
refused), and the SHA-256 of the exact bytes being embedded must equal the digest recorded at
export time. Anything missing or different stops the build (fail closed), so the page can
never play audio other than the audio its transcripts and CTC frames came from.
If the folder moved (e.g. building on another computer), pass its new location as --audio-dir.

On the page:  Space = play / pause,  R = restart,  E = show / hide the answer + errors,
              S = 1x / 0.5x speed,  1-9 = switch clip,  click the waveform to jump.
Everything shown is read from the JSON: model texts and per-frame CTC numbers are real
outputs; only the "appearing over time" animation is presentation.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch_asr.demo_audio import (  # noqa: E402
    DEFAULT_DEMO_DIR,
    DemoAudioError,
    REPO_ROOT,
    approved_demo_dir,
    read_verified,
    resolve_demo_audio,
)

MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
        ".flac": "audio/flac", ".ogg": "audio/ogg"}


def build(data: dict, audio_dir: Path = DEFAULT_DEMO_DIR, title: str = "CodeSwitch-ASR demo") -> str:
    """Return the page HTML. Raises DemoAudioError if any clip's audio is not allowed or
    is not byte-identical to the audio recorded at export time."""
    folder = approved_demo_dir(audio_dir)
    for clip in data["clips"]:
        rel = clip.get("audio_relpath")
        if not rel:
            raise DemoAudioError(f"clip {clip.get('id')}: no audio_relpath in the data; "
                                 "re-run scripts/export_demo_data.py")
        real = resolve_demo_audio(folder / rel, folder)
        audio = read_verified(real, clip.get("audio_sha256"))   # the exact bytes we embed
        mime = MIME.get(real.suffix.lower(), "audio/wav")
        clip["audio_src"] = f"data:{mime};base64," + base64.b64encode(audio).decode()
        clip["audio_relpath"] = real.name       # do not ship local folder names in the page
    # "<" is escaped so no text in the data can close or confuse the <script> block
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    # last line of defense: the page is meant to be shown publicly, so no local folder names
    for local in {str(REPO_ROOT), str(Path.home()), str(folder)}:
        if len(local) > 1 and (local in payload or json.dumps(local)[1:-1] in payload):
            raise DemoAudioError(f"the demo data contains a local path ({local}); "
                                 "re-run scripts/export_demo_data.py with this version")
    return (TEMPLATE.replace("__TITLE__", html.escape(title))
                    .replace("__DEMO_DATA__", payload))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("outputs/demo/demo_data.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/demo/CodeSwitch-ASR-Demo.html"))
    p.add_argument("--audio-dir", type=Path, default=DEFAULT_DEMO_DIR,
                   help="approved demo audio folder (default: recordings/demo)")
    p.add_argument("--title", default="CodeSwitch-ASR — same clip, two models")
    args = p.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    try:
        page = build(data, args.audio_dir, args.title)
    except DemoAudioError as exc:
        raise SystemExit(f"refusing to build the page: {exc}") from None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {len(data['clips'])} clip(s))")


# Colors follow the slides: ink #141B2D, paper #F7F5F0, Chinese #E0603A, English #2F6FD0,
# B #3F2D9C, Whisper #8B9099.
TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --ink: #141B2D; --paper: #F7F5F0; --card: #FFFFFF; --line: #E4E0D6; --muted: #6B7080;
    --zh: #E0603A; --en: #2F6FD0; --ours: #3F2D9C; --whisper: #8B9099; --err: #C62828;
    --sans: "Inter", -apple-system, "Segoe UI", "PingFang SC", "Hiragino Sans GB",
            "Noto Sans SC", "Microsoft YaHei", sans-serif;
    --head: "Space Grotesk", var(--sans);
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--sans); }
  body { min-height: 100vh; display: flex; flex-direction: column; }
  header { background: var(--ink); color: var(--paper); padding: 14px 28px;
           display: flex; align-items: center; gap: 20px; }
  header h1 { font-family: var(--head); font-size: 22px; margin: 0; font-weight: 600; flex: 1; }
  header .sub { font-size: 13px; opacity: .7; font-weight: 400; margin-left: 10px; }
  .tabs button { background: transparent; color: var(--paper); border: 1px solid #ffffff40;
                 border-radius: 6px; padding: 5px 12px; margin-left: 6px; font: inherit;
                 font-size: 14px; cursor: pointer; }
  .tabs button.on { background: var(--paper); color: var(--ink); }
  main { flex: 1; padding: 18px 28px 8px; display: flex; flex-direction: column; gap: 14px;
         max-width: 1500px; width: 100%; margin: 0 auto; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
          padding: 12px 16px; }
  .card h2 { font-size: 13px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
             color: var(--muted); margin: 0 0 8px; display: flex; gap: 10px; align-items: baseline; }
  .card h2 .note { text-transform: none; letter-spacing: 0; font-weight: 400; }
  canvas { display: block; width: 100%; }
  #wave { height: 92px; cursor: pointer; }
  .ctcwrap { display: grid; grid-template-columns: 1fr 270px; gap: 18px; }
  #spikes { height: 150px; cursor: pointer; }
  .top5 { font-size: 14px; }
  .top5 .hdr { color: var(--muted); font-size: 12px; margin-bottom: 6px; }
  .top5 .row { display: grid; grid-template-columns: 74px 1fr 46px; gap: 8px; align-items: center;
               height: 24px; }
  .top5 .sym { font-weight: 600; text-align: right; white-space: nowrap; overflow: hidden; }
  .top5 .bar { height: 14px; border-radius: 3px; background: var(--line); position: relative; }
  .top5 .bar i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; }
  .top5 .pct { font-variant-numeric: tabular-nums; color: var(--muted); text-align: right; }
  .rows { display: flex; flex-direction: column; gap: 10px; }
  .trow { display: grid; grid-template-columns: 250px 1fr 130px; gap: 14px; align-items: start;
          padding: 10px 0; border-top: 1px solid var(--line); }
  .trow:first-child { border-top: 0; }
  .who { font-weight: 600; font-size: 15px; display: flex; gap: 8px; align-items: flex-start; }
  .who .sw { width: 12px; height: 12px; border-radius: 3px; margin-top: 4px; flex: none; }
  .who small { display: block; font-weight: 400; color: var(--muted); font-size: 12px; margin-top: 2px; }
  .toks { font-size: 26px; line-height: 1.85; min-height: 46px; max-height: 200px; overflow-y: auto;
          word-break: break-word; padding-top: 12px; }
  .tok { display: inline-block; margin: 0 1px; padding: 0 2px; border-radius: 4px;
         transition: opacity .12s; position: relative; }
  .tok.en { margin: 0 6px; }
  .tok.zh { color: var(--zh); } .tok.en { color: var(--en); }
  .tok.hide { opacity: 0; }
  .tok.sub { background: #C628281A; box-shadow: inset 0 -3px 0 var(--err); }
  .tok.ins { background: #C628281A; outline: 2px dashed var(--err); outline-offset: -2px; }
  .tok.del { color: #9AA0AC !important; text-decoration: line-through var(--err) 2px;
             outline: 2px dotted #9AA0AC; outline-offset: -2px; }
  .tok .was { position: absolute; left: 50%; transform: translateX(-50%); top: -14px;
              font-size: 12px; line-height: 1; color: var(--err); white-space: nowrap; }
  .placeholder { color: var(--muted); font-size: 16px; font-style: italic; }
  .mer { text-align: right; font-variant-numeric: tabular-nums; }
  .mer b { font-family: var(--head); font-size: 26px; display: block; }
  .mer span { font-size: 12px; color: var(--muted); }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .controls button { font: inherit; font-size: 15px; padding: 8px 16px; border-radius: 8px;
                     border: 1px solid var(--ink); background: var(--card); color: var(--ink);
                     cursor: pointer; }
  .controls button.primary { background: var(--ink); color: var(--paper); min-width: 110px; }
  .controls .time { font-variant-numeric: tabular-nums; color: var(--muted); margin-left: 6px; }
  .legend { margin-left: auto; display: flex; gap: 14px; font-size: 13px; color: var(--muted);
            flex-wrap: wrap; }
  .legend .k { display: inline-block; width: 22px; height: 14px; vertical-align: -2px;
               margin-right: 5px; border-radius: 3px; }
  footer { font-size: 11.5px; color: var(--muted); padding: 6px 28px 14px; max-width: 1500px;
           width: 100%; margin: 0 auto; line-height: 1.5; }
</style>
</head>
<body>
<header>
  <h1>Same recording, two models <span class="sub">precomputed outputs · plays offline</span></h1>
  <div class="tabs" id="tabs"></div>
</header>
<main>
  <section class="card">
    <h2>Audio <span class="note" id="clipinfo"></span></h2>
    <canvas id="wave"></canvas>
  </section>
  <section class="card">
    <h2><span id="ctctitle">Our model</span> — what CTC outputs every 20 ms
      <span class="note">gray line = P(blank) · colored spike = a symbol is emitted</span></h2>
    <div class="ctcwrap">
      <canvas id="spikes"></canvas>
      <div class="top5" id="top5"></div>
    </div>
  </section>
  <section class="card">
    <h2>Transcripts <span class="note" id="tnote"></span></h2>
    <div class="rows" id="rows"></div>
  </section>
  <div class="controls">
    <button class="primary" id="play">▶ Play</button>
    <button id="restart">⟲ Restart</button>
    <button id="reveal">Show answer (E)</button>
    <button id="speed">1×</button>
    <span class="time" id="time">0.00 s</span>
    <div class="legend">
      <span><i class="k" style="background:var(--zh)"></i>中文 character</span>
      <span><i class="k" style="background:var(--en)"></i>English word</span>
      <span><i class="k" style="box-shadow:inset 0 -3px 0 var(--err);background:#C628281A"></i>substitution</span>
      <span><i class="k" style="outline:2px dashed var(--err);outline-offset:-2px"></i>insertion</span>
      <span><i class="k" style="outline:2px dotted #9AA0AC;outline-offset:-2px"></i>deletion (missed)</span>
    </div>
  </div>
</main>
<footer id="prov"></footer>
<audio id="audio" preload="auto"></audio>
<script id="demo-data" type="application/json">__DEMO_DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("demo-data").textContent);
const P = DATA.provenance || {};
const $ = (id) => document.getElementById(id);
const audio = $("audio");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLORS = { zh: css("--zh"), en: css("--en"), ink: css("--ink"), line: css("--line"),
                 muted: css("--muted"), ours: css("--ours"), whisper: css("--whisper") };
const CJK = /^[㐀-䶿一-鿿〇]$/;
let clipIdx = 0, revealed = false, lastFrame = -1;

const clip = () => DATA.clips[clipIdx];
const ctcOf = (c) => c.models.find((m) => m.kind === "ctc");
const symLabel = (s) => s === "<blank>" ? "blank" : s === "|" ? "␣ space" : s;
const symColor = (s) => s === "<blank>" || s === "|" ? COLORS.muted : CJK.test(s) ? COLORS.zh : COLORS.en;
const pct = (x) => (100 * x).toFixed(x < 0.1 ? 1 : 0) + "%";

function setupCanvas(cv) {
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(r.width * d) || cv.height !== Math.round(r.height * d)) {
    cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
  }
  const g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0);
  return [g, r.width, r.height];
}

function drawWave(t) {
  const c = clip(), [g, w, h] = setupCanvas($("wave"));
  g.clearRect(0, 0, w, h);
  const n = c.peaks.length, bw = w / n, mid = (h - 16) / 2, x0 = (t / c.duration) * w;
  for (let i = 0; i < n; i++) {
    const x = i * bw, a = Math.max(1, c.peaks[i] * mid * 0.95);
    g.fillStyle = x <= x0 ? COLORS.ink : "#CFCBC0";
    g.fillRect(x, mid - a, Math.max(bw - 0.4, 0.6), 2 * a);
  }
  axis(g, w, h, c.duration);
  playhead(g, x0, h - 16);
}

function axis(g, w, h, dur) {
  g.fillStyle = COLORS.muted; g.font = "11px " + css("--sans"); g.textBaseline = "bottom";
  const step = dur > 12 ? 2 : dur > 5 ? 1 : 0.5;
  for (let s = 0; s <= dur + 1e-6; s += step) {
    const x = (s / dur) * w;
    g.textAlign = s === 0 ? "left" : x > w - 20 ? "right" : "center";
    g.fillText(s.toFixed(step < 1 ? 1 : 0) + " s", x, h);
  }
}

function playhead(g, x, h) {
  g.strokeStyle = COLORS.ink; g.lineWidth = 2;
  g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
}

function drawSpikes(t) {
  const c = clip(), m = ctcOf(c), [g, w, h] = setupCanvas($("spikes"));
  g.clearRect(0, 0, w, h);
  if (!m) return;
  const F = m.frames, n = F.blank_p.length, dur = c.duration;
  const top = 22, base = h - 18, H = base - top;
  const fx = (i) => ((i + 0.5) * F.hop / dur) * w;
  const shown = (i) => revealed || i * F.hop <= t;
  g.strokeStyle = COLORS.line; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, base); g.lineTo(w, base); g.stroke();
  // P(blank) line
  g.strokeStyle = "#B9B6AE"; g.lineWidth = 1.5; g.beginPath();
  let started = false;
  for (let i = 0; i < n && shown(i); i++) {
    const y = base - F.blank_p[i] * H;
    if (!started) { g.moveTo(fx(i), y); started = true; } else g.lineTo(fx(i), y);
  }
  g.stroke();
  // emitted symbols (argmax is not blank)
  const bw = Math.max(2, (F.hop / dur) * w * 0.8);
  g.font = "600 15px " + css("--sans"); g.textAlign = "center"; g.textBaseline = "bottom";
  let lastLabelX = -1e9;
  for (let i = 0; i < n && shown(i); i++) {
    if (F.argmax_blank[i]) continue;
    const s = F.argmax[i], p = F.top[i][0][1], x = fx(i);
    g.fillStyle = symColor(s);
    g.fillRect(x - bw / 2, base - p * H, bw, p * H);
    const runStart = i === 0 || F.argmax[i - 1] !== s;
    if (runStart && s !== "|" && x - lastLabelX > 12) {
      g.fillText(s.length > 8 ? s.slice(0, 7) + "…" : s, x, base - p * H - 3);
      lastLabelX = x;
    }
  }
  axis(g, w, h, dur);
  if (!revealed || audio.currentTime > 0) playhead(g, (t / dur) * w, base);
}

function drawTop5(t) {
  const m = ctcOf(clip());
  if (!m) { $("top5").innerHTML = ""; return; }
  const F = m.frames, i = Math.min(F.top.length - 1, Math.max(0, Math.floor(t / F.hop)));
  if (i === lastFrame) return;
  lastFrame = i;
  let s = `<div class="hdr">Frame ${i} · ${(i * F.hop).toFixed(2)}–${((i + 1) * F.hop).toFixed(2)} s · top 5 of ${F.vocab_size ? F.vocab_size.toLocaleString("en-US") : "?"} symbols</div>`;
  for (const [sym, p] of F.top[i]) {
    s += `<div class="row"><span class="sym" style="color:${symColor(sym)}">${esc(symLabel(sym))}</span>` +
         `<span class="bar"><i style="width:${(100 * p).toFixed(1)}%;background:${symColor(sym)}"></i></span>` +
         `<span class="pct">${pct(p)}</span></div>`;
  }
  $("top5").innerHTML = s;
}

function esc(s) { return String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch])); }

function timingNote(m) {
  if (m.kind === "ctc") return m.timing === "ctc_frames" ? "timing = CTC emission frames" : "timing ≈ spread evenly";
  return m.timing === "word_timestamps" ? "timing ≈ Whisper word timestamps" : "timing ≈ spread evenly (decodes the whole clip at once)";
}

function buildRows() {
  const c = clip(), ref = c.reference.tokens;
  let s = "";
  for (const m of c.models) {
    const color = m.kind === "ctc" ? COLORS.ours : COLORS.whisper;
    let toks = "";
    if (!revealed) {
      m.tokens.forEach((k) => {
        toks += `<span class="tok ${k.lang} hide" data-time="${k.time}">${esc(k.t)}</span>`;
      });
      if (!m.tokens.length) toks = `<span class="placeholder">(no output)</span>`;
    } else {
      for (const [ri, hi, op] of m.pairs) {
        if (op === "del") {
          toks += `<span class="tok ${ref[ri].lang} del" title="missed">${esc(ref[ri].t)}</span>`;
        } else {
          const k = m.tokens[hi];
          const was = op === "sub" ? `<span class="was">${esc(ref[ri].t)}</span>` : "";
          toks += `<span class="tok ${k.lang} ${op === "eq" ? "" : op}">${was}${esc(k.t)}</span>`;
        }
      }
    }
    const e = m.errors;
    const mer = revealed
      ? `<b>${(100 * e.mer).toFixed(1)}%</b><span>MER on this clip<br>S ${e.S} · D ${e.D} · I ${e.I} / N ${e.N}</span>`
      : "";
    s += `<div class="trow"><div class="who"><i class="sw" style="background:${color}"></i>` +
         `<div>${esc(m.label)}<small>${esc(timingNote(m))}</small></div></div>` +
         `<div class="toks">${toks}</div><div class="mer">${mer}</div></div>`;
  }
  const refToks = revealed
    ? ref.map((k) => `<span class="tok ${k.lang}">${esc(k.t)}</span>`).join("")
    : `<span class="placeholder">shown after playback — press E</span>`;
  s += `<div class="trow"><div class="who"><i class="sw" style="background:${COLORS.ink}"></i>` +
       `<div>What was said<small>reference (our script)</small></div></div>` +
       `<div class="toks">${refToks}</div><div class="mer"></div></div>`;
  $("rows").innerHTML = s;
  $("tnote").textContent = revealed
    ? "small red text above a word = what the reference has there"
    : "words appear as the audio plays";
}

function updateTokens(t) {
  if (revealed) return;
  document.querySelectorAll(".tok[data-time]").forEach((el) => {
    el.classList.toggle("hide", parseFloat(el.dataset.time) > t);
  });
}

function frame() {
  const t = audio.currentTime || 0;
  drawWave(t); drawSpikes(t); drawTop5(t); updateTokens(t);
  $("time").textContent = `${t.toFixed(2)} / ${clip().duration.toFixed(2)} s`;
  if (!audio.paused) requestAnimationFrame(frame);
}

function setReveal(on) {
  revealed = on;
  $("reveal").textContent = on ? "Hide answer (E)" : "Show answer (E)";
  buildRows(); frame();
}

function loadClip(i) {
  clipIdx = i; lastFrame = -1;
  audio.pause(); audio.src = clip().audio_src; audio.currentTime = 0;
  document.querySelectorAll("#tabs button").forEach((b, k) => b.classList.toggle("on", k === i));
  const c = clip(), m = ctcOf(c);
  $("clipinfo").textContent = `${c.id} · ${c.duration.toFixed(1)} s` +
    (m ? ` · ${m.frames.blank_p.length} CTC frames` : "");
  $("ctctitle").textContent = m ? m.label : "Our model";
  $("play").textContent = "▶ Play";
  setReveal(false);
}

function togglePlay() { if (audio.paused) audio.play(); else audio.pause(); }

audio.addEventListener("play", () => { $("play").textContent = "❚❚ Pause"; requestAnimationFrame(frame); });
audio.addEventListener("pause", () => { $("play").textContent = "▶ Play"; frame(); });
audio.addEventListener("ended", () => { $("play").textContent = "▶ Play"; setReveal(true); });
audio.addEventListener("seeked", frame);
$("play").onclick = togglePlay;
$("restart").onclick = () => { audio.pause(); audio.currentTime = 0; setReveal(false); };
$("reveal").onclick = () => setReveal(!revealed);
$("speed").onclick = () => {
  audio.playbackRate = audio.playbackRate === 1 ? 0.5 : 1;
  $("speed").textContent = audio.playbackRate === 1 ? "1×" : "0.5×";
};
for (const id of ["wave", "spikes"]) {
  $(id).addEventListener("click", (ev) => {
    const r = ev.currentTarget.getBoundingClientRect();
    audio.currentTime = ((ev.clientX - r.left) / r.width) * clip().duration;
    frame();
  });
}
document.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "BUTTON" && ev.key === " ") ev.preventDefault();
  if (ev.key === " ") { ev.preventDefault(); togglePlay(); }
  else if (ev.key === "r" || ev.key === "R") $("restart").click();
  else if (ev.key === "e" || ev.key === "E") setReveal(!revealed);
  else if (ev.key === "s" || ev.key === "S") $("speed").click();
  else if (/^[1-9]$/.test(ev.key) && +ev.key <= DATA.clips.length) loadClip(+ev.key - 1);
  else if (ev.key === "ArrowRight") { audio.currentTime = Math.min(clip().duration, audio.currentTime + 1); }
  else if (ev.key === "ArrowLeft") { audio.currentTime = Math.max(0, audio.currentTime - 1); }
});
window.addEventListener("resize", () => { lastFrame = -1; frame(); });

$("tabs").innerHTML = DATA.clips.length > 1
  ? DATA.clips.map((c, i) => `<button>${i + 1} · ${esc(c.id)}</button>`).join("") : "";
document.querySelectorAll("#tabs button").forEach((b, i) => (b.onclick = () => loadClip(i)));

const epoch = P.ctc_best_epoch ? `best checkpoint = epoch ${P.ctc_best_epoch}` : "best checkpoint";
const dev = P.ctc_full_dev_mer != null ? `, public-dev MER ${(100 * P.ctc_full_dev_mer).toFixed(2)}%` : "";
$("prov").innerHTML = esc(
  `Real model outputs, computed beforehand. ${P.ctc_label || "Ours"}: ${epoch}${dev}` +
  (P.wandb_run ? ` · W&B run ${P.wandb_run}` : "") + ` · ${P.ctc_decoding || "greedy CTC"}. ` +
  (P.whisper && P.whisper !== "none" ? `${P.whisper}: zero-shot, ${P.whisper_decoding}. ` : "") +
  `Scored with our MER normalization (1 token = 1 Chinese character or 1 English word). ` +
  `Generated ${P.created || ""} by ${P.script || "export_demo_data.py"} @ ${P.git_commit || "?"}. ` +
  `Demo clips are new scripted recordings, not from our train or test sets.`);

loadClip(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
