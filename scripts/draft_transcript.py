"""自录长音频 -> 按停顿切成短段 -> Whisper large-v2 逐段转写 -> CSV 初稿, 供人工校对。

流程:
  1. 按音量找停顿, 把整场录音切成几秒长的小段 (安静部分, 包括开头/结尾的 room tone, 直接丢掉)
  2. 每一小段单独交给 Whisper 识别
  3. 输出 CSV: 一行 = 一小段, 带准确的开始/结束时间 (单位: 秒, 对应原始录音)

用法:
  只切分不转写 (几秒钟, 用来检查切得好不好):
    uv run python scripts/draft_transcript.py recordings/xxx.wav --vad-only --out recordings/xxx_segments.csv
  试跑前 20 段:
    uv run python scripts/draft_transcript.py recordings/xxx.wav --max-segments 20 --out recordings/xxx_test.csv
  整场:
    uv run python scripts/draft_transcript.py recordings/xxx.wav --out recordings/xxx_draft.csv
"""
import argparse, csv, wave
import numpy as np

HOP = 0.03  # 每 30 毫秒算一次音量


def load_channel(path, channel):
    """读 wav, 只取其中一个声道, 转成 [-1, 1] 的 float32。"""
    with wave.open(path, "rb") as w:
        n_ch, sr, width = w.getnchannels(), w.getframerate(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    assert width == 2, "只支持 16-bit wav"
    x = np.frombuffer(raw, dtype=np.int16).reshape(-1, n_ch)  # 形状 (帧数, 声道数)
    return x[:, channel].astype(np.float32) / 32768.0, sr      # 取一列, 缩放到 [-1, 1]


def find_segments(audio, sr, margin_db, min_gap, min_len, max_len, pad):
    """按音量切段, 返回 [(开始秒, 结束秒), ...]。"""
    hop = int(HOP * sr)
    nf = len(audio) // hop
    frames = audio[: nf * hop].reshape(nf, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)  # 每 30 ms 的音量 (dB)

    noise = np.percentile(db, 10)          # 最安静的 10% 当作底噪
    active = db > noise + margin_db        # 比底噪响 margin_db 以上 = 有人在说话
    print(f"底噪 {noise:.1f} dB, 阈值 {noise + margin_db:.1f} dB")

    # 1) 找出连续"有声"的区间
    runs, i = [], 0
    while i < nf:
        if active[i]:
            j = i
            while j < nf and active[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1

    # 2) 停顿短于 min_gap 秒的, 视为同一句, 合并
    merged = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * HOP < min_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    # 3) 太短的丢掉 (拍手、碰桌子之类)
    merged = [s for s in merged if (s[1] - s[0]) * HOP >= min_len]

    # 4) 超过 max_len 秒的, 在最安静的那一帧切开, 直到都不超过
    out = []

    def split(a, b):
        if (b - a) * HOP <= max_len:
            out.append((a, b, True))
            return
        lo, hi = a + int(max_len * 0.3 / HOP), a + int(max_len / HOP)
        c = lo + int(np.argmin(db[lo:hi]))
        split(a, c)
        split(c, b)

    for a, b in merged:
        split(a, b)

    # 5) 前后各留 pad 秒, 免得把句首句尾的辅音切掉; 不和上一段重叠
    total = len(audio) / sr
    segs = []
    for a, b, _ in out:
        s, e = max(0.0, a * HOP - pad), min(total, b * HOP + pad)
        if segs and s < segs[-1][1]:
            s = segs[-1][1]
        segs.append((round(s, 2), round(e, 2)))
    return segs


def build_asr(model_name):
    """加载 Whisper。"""
    import torch
    from transformers import pipeline

    # 有 NVIDIA 显卡用 cuda (Charlie), Mac 用 mps (你), 都没有就 cpu
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float32
    else:
        device, dtype = "cpu", torch.float32
    print(f"device = {device}")
    return pipeline("automatic-speech-recognition", model=model_name, device=device, dtype=dtype)


def transcribe(asr, audio, sr, segs, batch_size, language):
    """每一小段单独交给 Whisper, 按指定语言转写, 返回文字列表。"""
    inputs = [{"raw": audio[int(s * sr): int(e * sr)], "sampling_rate": sr} for s, e in segs]
    results = asr(
        inputs,
        batch_size=batch_size,
        # 固定语言 + 转写; 一步只挑最可能的字 (greedy), 不做"不满意就重来"
        generate_kwargs={"language": language, "task": "transcribe", "num_beams": 1, "temperature": 0.0},
    )
    texts = [r["text"].strip() for r in results]

    if language == "zh":
        # Whisper 常输出繁体字, 转成简体方便校对 (没装 opencc 就跳过)
        try:
            from opencc import OpenCC
            t2s = OpenCC("t2s").convert
            texts = [t2s(t) for t in texts]
        except Exception:
            pass
    return texts


def mmss(t):
    """秒 -> mm:ss, 方便在播放器里跳到这个时间。"""
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--out", required=True)
    ap.add_argument("--channel", type=int, default=1)       # 板子上有声音的是 ch1 / ch3, 主用 ch1
    ap.add_argument("--model", default="openai/whisper-large-v2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--margin-db", type=float, default=6.0)  # 比底噪响多少 dB 算"有人说话"
    ap.add_argument("--min-gap", type=float, default=1.0)    # 停顿超过几秒才切开
    ap.add_argument("--min-len", type=float, default=0.3)    # 短于几秒的丢掉
    ap.add_argument("--max-len", type=float, default=15.0)   # 一段最长几秒
    ap.add_argument("--pad", type=float, default=0.3)        # 每段前后多留几秒
    ap.add_argument("--vad-only", action="store_true")       # 只切分, 不跑 Whisper
    ap.add_argument("--max-segments", type=int, default=None)  # 试跑时只转写前几段
    args = ap.parse_args()

    audio, sr = load_channel(args.wav, args.channel)
    assert sr == 16000, f"采样率是 {sr}, 需要 16000"

    segs = find_segments(audio, sr, args.margin_db, args.min_gap, args.min_len, args.max_len, args.pad)
    lens = np.array([e - s for s, e in segs])
    print(f"切出 {len(segs)} 段: 中位数 {np.median(lens):.1f} 秒, 最长 {lens.max():.1f} 秒, "
          f"共 {lens.sum() / 60:.1f} 分钟, 从 {segs[0][0]:.1f} 秒到 {segs[-1][1]:.1f} 秒")
    if args.max_segments:
        segs = segs[: args.max_segments]

    # 跑两遍: 按中文转写一遍, 按英文转写一遍。
    # 原因: 固定成中文时, 纯英文的段会被翻译成中文 (比如 "working on my final project" -> "我正在努力完成我的最终任务")。
    # 校对时, 纯英文的行从 draft_en 拿, 其他行从 draft_zh 拿。
    if args.vad_only:
        zh = en = [""] * len(segs)
    else:
        asr = build_asr(args.model)
        print("中文转写 ...")
        zh = transcribe(asr, audio, sr, segs, args.batch_size, "zh")
        print("英文转写 ...")
        en = transcribe(asr, audio, sr, segs, args.batch_size, "en")

    # utf-8-sig: 让 Excel / Numbers 打开时中文不乱码
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "start", "end", "dur", "start_mmss", "speaker",
                                          "draft_zh", "draft_en", "text"])
        w.writeheader()
        for i, ((s, e), tz, te) in enumerate(zip(segs, zh, en)):
            w.writerow({"id": f"{i:04d}", "start": s, "end": e, "dur": round(e - s, 2), "start_mmss": mmss(s),
                        "speaker": "", "draft_zh": tz, "draft_en": te, "text": tz})
    print(f"写出 {len(segs)} 段 -> {args.out}")


if __name__ == "__main__":
    main()
