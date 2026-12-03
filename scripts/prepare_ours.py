"""把我们自己录的 4 场对话 (recordings/*_final.csv) 变成和 CS-Dialogue 同格式的 manifest。

做三件事:
  1. 按 final CSV 的 start / end 把板 1 的长录音切成一句一个 wav  -> recordings/ours/audio/
  2. 写 manifest (列和 CS-Dialogue 一样: id,audio_path,text,TAG,speaker,split,duration,
     后面再加几列我们自己的信息, 读 manifest 的代码用 DictReader, 多的列不影响)
       recordings/ours/manifest.csv        全部
       recordings/ours/train_manifest.csv  第 1、2 场 (训练)
       recordings/ours/test_manifest.csv   第 3、4 场 (测试)
  3. 把每场开头 / 结尾没人说话的 room tone 导出成 wav -> recordings/room_tone/
     (给 augment.py 加噪音用)

用法 (在 CodeSwitch-ASR 文件夹里):
    uv run python scripts/prepare_ours.py
可选:
    --vocab <CS_DIALOGUE_ROOT>/processed/vocab.json   顺便统计我们的字有多少不在 CTC 词表里

TAG 怎么定: 用和 MER 同一个 normalize.tokenize() 切成 token,
  只有中文字 -> <CN>;  只有英文词 -> <EN>;  两种都有 -> <MIX>
标签 <laugh> <overlap> <name> 会被 tokenize() 删掉 (和 CS-Dialogue 的 <FIL/> <SPK/> 一样处理),
所以原文 text 里保留标签, 另外用 has_overlap / has_name 两列标出来, 分析时可以筛掉。
删掉标签以后一个 token 都不剩的句子 (比如只有 "<laugh>") 不进 manifest。
"""

from __future__ import annotations

import argparse
import csv
import json
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from codeswitch_asr.normalize import tokenize

# ---- 每场的信息 ----------------------------------------------------------------------
# room tone = 录音里没人说话的区间 (秒)。None 表示一直到录音结尾。
SESSIONS = {
    1: {"split": "train", "room_tone": [(5, 67), (1031, 1070)]},
    2: {"split": "train", "room_tone": [(2, 68), (1857, None)]},
    3: {"split": "test",  "room_tone": [(3, 68)]},
    4: {"split": "test",  "room_tone": [(6, 74)]},
}
CHANNEL = 1             # 板子 4 个声道里有声音的是 ch1 / ch3, 和转写、切 clips 时一样用 ch1
SAMPLE_RATE = 16_000

FIELDS = ["id", "audio_path", "text", "TAG", "speaker", "split", "duration",
          # 下面是我们自己加的列
          "session", "segment_id", "start", "end", "has_overlap", "has_name"]


def load_channel(path: Path) -> np.ndarray:
    """读 wav, 只取 CHANNEL 那一列, 返回 int16 数组。"""
    with wave.open(str(path), "rb") as w:
        n_ch, sr, width = w.getnchannels(), w.getframerate(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    assert sr == SAMPLE_RATE and width == 2, f"{path}: 需要 16 kHz 16-bit, 实际 {sr} Hz {8*width}-bit"
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, n_ch)[:, CHANNEL]


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(SAMPLE_RATE)
        o.writeframes(audio.tobytes())


def tag_of(tokens: list[str]) -> str:
    """<CN> / <EN> / <MIX>: 看 token 里有没有中文字、有没有英文词。"""
    has_cn = any("㐀" <= t[0] <= "鿿" or t == "〇" for t in tokens)
    has_en = any(t[0].isascii() and t[0].isalpha() for t in tokens)
    return "<MIX>" if has_cn and has_en else ("<CN>" if has_cn else "<EN>")


def db(audio: np.ndarray) -> float:
    """平均音量 (dBFS), 用来检查 room tone 里是不是真的没人说话。"""
    rms = np.sqrt(np.mean((audio.astype(np.float64) / 32768.0) ** 2)) + 1e-12
    return 20 * np.log10(rms)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", type=Path, default=Path("recordings"))
    ap.add_argument("--vocab", type=Path, default=None, help="CS-Dialogue 的 processed/vocab.json (可选)")
    args = ap.parse_args()

    rec = args.recordings
    out_dir = rec / "ours"
    tone_dir = rec / "room_tone"
    rows: list[dict] = []
    dropped: list[tuple[str, str]] = []

    for n, info in SESSIONS.items():
        name = f"session{n:02d}_{info['split']}"
        final_csv = rec / f"{name}_final.csv"
        audio = load_channel(rec / f"{name}_board1.wav")
        total_sec = len(audio) / SAMPLE_RATE

        # ---- 1 + 2: 每句切一个 wav, 记一行 manifest ----
        with final_csv.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                text = r["text"].strip()
                seg = f"{int(float(r['id'])):04d}"       # Numbers 可能把 0001 存成 1
                utt_id = f"OURS_S{n:02d}_{seg}"
                tokens = tokenize(text)
                if not tokens:                          # 只有 <laugh> 之类, 没有能评分的字
                    dropped.append((utt_id, text))
                    continue
                start, end = float(r["start"]), float(r["end"])
                clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
                rel = Path("audio") / f"{utt_id}.wav"
                write_wav(out_dir / rel, clip)
                rows.append({
                    "id": utt_id,
                    "audio_path": rel.as_posix(),
                    "text": text,
                    "TAG": tag_of(tokens),
                    "speaker": f"ours_s{n:02d}",        # 说话人没逐句标, 先用场次代替
                    "split": info["split"],
                    "duration": f"{len(clip) / SAMPLE_RATE:.3f}",
                    "session": n,
                    "segment_id": seg,
                    "start": f"{start:.2f}",
                    "end": f"{end:.2f}",
                    "has_overlap": int("<overlap>" in text),
                    "has_name": int("<name>" in text),
                })

        # ---- 3: room tone ----
        for k, (a, b) in enumerate(info["room_tone"], start=1):
            b = total_sec if b is None else b
            piece = audio[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)]
            path = tone_dir / f"{name}_roomtone{k}.wav"
            write_wav(path, piece)
            print(f"room tone  {path.name:34s} {b - a:6.1f} s   平均 {db(piece):6.1f} dBFS")

    # ---- 写 manifest (utf-8-sig, 和 CS-Dialogue 的 manifest 一样带 BOM) ----
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, keep in [("manifest.csv", None), ("train_manifest.csv", "train"), ("test_manifest.csv", "test")]:
        with (out_dir / fname).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(r for r in rows if keep is None or r["split"] == keep)

    # ---- 统计 ----
    summary: dict = {"dropped_no_tokens": [d[0] for d in dropped]}
    print(f"\n没有可评分 token、没放进 manifest 的句子: {len(dropped)}  {[d[1] for d in dropped]}")
    for split in ("train", "test"):
        sel = [r for r in rows if r["split"] == split]
        minutes = sum(float(r["duration"]) for r in sel) / 60
        tags = Counter(r["TAG"] for r in sel)
        n_tok = sum(len(tokenize(r["text"])) for r in sel)
        ov = sum(r["has_overlap"] for r in sel)
        nm = sum(r["has_name"] for r in sel)
        print(f"{split:5s}: {len(sel):4d} 句  {minutes:5.1f} 分钟  {n_tok:5d} token  "
              f"{dict(sorted(tags.items()))}  有<overlap> {ov} 句, 有<name> {nm} 句")
        summary[split] = {"utterances": len(sel), "minutes": round(minutes, 2), "tokens": n_tok,
                          "tags": dict(tags), "has_overlap": ov, "has_name": nm}

    # ---- (可选) 有多少字不在 CTC 词表里: 这些字训练 / 预测时都会变成 [UNK] ----
    if args.vocab:
        vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
        chars = Counter(ch for r in rows for ch in "|".join(tokenize(r["text"])))
        oov = {c: k for c, k in chars.items() if c not in vocab}
        share = sum(oov.values()) / sum(chars.values())
        print(f"\n不在词表里的字符: {len(oov)} 种, 占全部字符 {share:.2%}: "
              f"{sorted(oov.items(), key=lambda x: -x[1])[:30]}")
        summary["oov"] = {"types": len(oov), "share": round(share, 4), "chars": oov}

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {len(rows)} 句 -> {out_dir}/manifest.csv (+ train_manifest.csv, test_manifest.csv)")


if __name__ == "__main__":
    main()
