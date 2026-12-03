"""감정 인식 방법 비교: 규칙(prosody) vs emotion2vec vs 혼합(hybrid).

정답이 있는 음성(파일명 앞부분 = 감정, 예: happy_0.wav)을 3초 조각으로 잘라 각 방법의 정확도를 잰다.
기본값은 등록 음성(profiles/<이름>/clips)을 사용 → 빠른 1차 점검용.
  ※ 규칙 방식은 평온 등록 음성을 기준선으로 쓰므로 평온 조각에서는 유리하게 나옴(같은 데이터).
     보고서용 수치는 등록에 쓰지 않은 별도 녹음으로 다시 재야 함: --dir test_wavs

실행:  python scripts/eval_emotion.py [--dir 폴더] [--seg 3] [--profile 이름]
"""
import argparse
import glob
import os
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np

from pipeline import config, emotion, stt
from pipeline import prosody as P
from pipeline.profile import Profile, list_profiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--seg", type=float, default=3.0)
    ap.add_argument("--profile", default=None)
    a = ap.parse_args()

    name = a.profile or list_profiles()[0]["name"]
    prof = Profile(name)
    folder = a.dir or str(config.PROFILE_DIR / name / "clips")
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))

    rows = []
    for f in files:
        label = Path(f).stem.split("_")[0]
        if label not in config.EMOTIONS:
            continue
        y, _ = librosa.load(f, sr=16000)
        n = int(a.seg * 16000)
        for i in range(0, max(1, len(y) - n // 2), n):
            seg = y[i:i + n]
            if len(seg) < n * 0.6 or np.sqrt(np.mean(seg ** 2)) < 0.005:
                continue
            text = stt.transcribe(seg)
            d = P.delta(P.extract(seg, text=text), prof.baseline)
            rows.append({"label": label, "rules": emotion.from_prosody(d), "e2v": emotion.from_emotion2vec(seg)})

    methods = {"규칙(prosody)": lambda r: r["rules"], "emotion2vec": lambda r: r["e2v"]}
    for w in (0.5, 0.7, 0.85):
        methods[f"혼합 w={w}"] = (lambda w: lambda r: emotion.mix(r["e2v"], r["rules"], w))(w)

    print(f"프로필 {name} · 조각 {len(rows)}개 · 감정별 {dict(Counter(r['label'] for r in rows))}\n")
    for mname, fn in methods.items():
        conf = defaultdict(Counter)
        for r in rows:
            conf[r["label"]][emotion.top(fn(r))[0]] += 1
        acc = sum(conf[k][k] for k in conf) / max(1, len(rows))
        per = "  ".join(f"{k}:{conf[k][k]}/{sum(conf[k].values())}" for k in config.EMOTIONS if k in conf)
        print(f"{mname:14s} 정확도 {acc*100:5.1f}%   {per}")
        for k in config.EMOTIONS:
            if k in conf:
                print(f"    정답 {k:7s} → " + ", ".join(f"{p}:{c}" for p, c in conf[k].most_common()))


if __name__ == "__main__":
    main()
