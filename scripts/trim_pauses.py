"""학습 데이터의 문장 중간 쉼 다듬기 → 새 코퍼스 폴더.

영어 녹음은 35% 문장에 중간 쉼(0.15초 이상)이 있었고, 학습한 모델이 이를 과장해서
합성 영어가 실제보다 2~3배 자주 끊겼다 (scripts/eval_synthesis.py, 2026-11-05).
학습·검증 문장의 중간 쉼을 --keep 초로 줄여 새 코퍼스를 만든다. 평가 문장(test.csv, T 블록)은 원본 그대로 복사.

실행: python scripts/trim_pauses.py --src hyunseo --dst hyunseo_np
      python scripts/finetune_xtts.py --name hyunseo_np --tag all_np --epochs 10
"""
import argparse
import shutil

import librosa
import numpy as np
import soundfile as sf

from pipeline import prosody as P
from pipeline.corpus import corpus_dir, read_meta


def shorten_pauses(y, sr, min_gap=0.15, keep=0.08, fade=0.01, top_db=30.0):
    """min_gap초 이상인 중간 쉼을 keep초로 줄임 (앞뒤 무음은 그대로, 이음매는 짧게 페이드)."""
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=int(sr * 0.01))
    if len(iv) < 2:
        return y, 0
    half, nf = int(keep * sr / 2), int(fade * sr)
    ramp = np.linspace(1, 0, nf, dtype=np.float32)
    out, pos, n = [], 0, 0
    for i in range(len(iv) - 1):
        a, b = iv[i][1], iv[i + 1][0]  # 쉼 구간 [a, b)
        if (b - a) / sr < min_gap:
            continue
        head = y[pos:a + half].copy()
        tail_start = b - half
        if nf and len(head) > nf:
            head[-nf:] *= ramp
        out.append(head)
        pos = tail_start
        n += 1
        if nf and pos + nf <= len(y):  # 다음 조각 시작은 페이드 인
            y = y.copy()
            y[pos:pos + nf] *= ramp[::-1]
    out.append(y[pos:])
    return np.concatenate(out).astype(np.float32), n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="hyunseo")
    ap.add_argument("--dst", default="hyunseo_np")
    ap.add_argument("--keep", type=float, default=0.08, help="남길 쉼 길이(초)")
    a = ap.parse_args()

    src, dst = corpus_dir(a.src), corpus_dir(a.dst)
    (dst / "wavs").mkdir(parents=True, exist_ok=True)
    test = {r["audio_file"] for r in read_meta(src / "test.csv")}
    for f in src.glob("*.csv"):
        shutil.copy(f, dst / f.name)
    stats = {}
    for name in ("train_ko.csv", "train_en.csv", "val_ko.csv", "val_en.csv"):
        before, after, cut = [], [], 0
        for r in read_meta(src / name):
            y, sr = sf.read(src / r["audio_file"], dtype="float32")
            y2, n = shorten_pauses(y, sr, keep=a.keep)
            sf.write(dst / r["audio_file"], y2, sr, subtype="PCM_16")
            before.append(P.pause_stats(y, sr)[0])
            after.append(P.pause_stats(y2, sr)[0])
            cut += n
        if before:
            stats[name] = (len(before), float(np.mean(before)), float(np.mean(after)), cut)
            print(f"{name:13s} {len(before):3d}문장 · 문장당 쉼 {np.mean(before):.2f} → {np.mean(after):.2f}개 · 줄인 쉼 {cut}개", flush=True)
    for f in test:  # 평가 문장은 원본 그대로
        shutil.copy(src / f, dst / f)
    print(f"평가 문장 {len(test)}개는 원본 그대로 복사 · 저장: {dst}")


if __name__ == "__main__":
    main()
