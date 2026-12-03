"""按转写 CSV 里每一行的 start / end, 把长录音切成一小段一小段的 wav (单声道, 16 kHz)。

用途:
  1. 校对时: 每一行对应一个小文件 (0000.wav, 0001.wav ...), 在 Finder 里选中按空格就能听
  2. 之后训练时: 用校对好的 CSV 再切一次, 就是训练用的音频

用法:
  uv run python scripts/cut_segments.py recordings/session01_train_draft.csv recordings/session01_train_board1.wav --out-dir recordings/session01_clips
"""
import argparse, csv, os, wave
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("wav")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--channel", type=int, default=1)  # 和转写时用同一个声道
    args = ap.parse_args()

    with wave.open(args.wav, "rb") as w:
        n_ch, sr, width = w.getnchannels(), w.getframerate(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    assert width == 2, "只支持 16-bit wav"
    audio = np.frombuffer(raw, dtype=np.int16).reshape(-1, n_ch)[:, args.channel]  # 只取一个声道

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        name = f"{int(r['id']):04d}"                       # Numbers 可能把 0001 变成 1, 这里补回 4 位
        s, e = int(float(r["start"]) * sr), int(float(r["end"]) * sr)
        with wave.open(os.path.join(args.out_dir, name + ".wav"), "wb") as o:
            o.setnchannels(1)
            o.setsampwidth(2)
            o.setframerate(sr)
            o.writeframes(audio[s:e].tobytes())
    print(f"切出 {len(rows)} 个片段 -> {args.out_dir}")


if __name__ == "__main__":
    main()
