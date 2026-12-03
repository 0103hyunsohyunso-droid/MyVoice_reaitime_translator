"""시험용 녹음(test_wavs)으로 감정 인식 평가 + '화자 맞춤형 감정 판별기' 실험.

A. 사전 학습만 (추가 학습 없음): 규칙 / emotion2vec / 혼합
B. 화자 맞춤 (등록 음성으로만 학습 → 시험 녹음으로 평가)  ← 실제 앱에서 가능한 방식
C. 화자 맞춤 상한선 (시험 녹음 자체로 5겹 교차검증)        ← 본인 녹음이 더 많으면 어디까지 오르나
특징 = emotion2vec 9개 감정 점수 + 화자 기준선 대비 운율 변화(피치·억양폭·음량·속도)

시험 녹음 파일명: 첫 글자 평/기/슬/화 (예: 평온1.m4a) 또는 neutral_01.wav 형식
실행: python scripts/eval_personal.py --dir test_wavs [--profile 이름]
"""
import argparse
import glob
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline import audio, config, emotion, stt
from pipeline import prosody as P
from pipeline.profile import Profile, list_profiles

EMOS = config.EMOTIONS
KO = {"평": "neutral", "기": "happy", "슬": "sad", "화": "angry"}  # 파일명 첫 글자 → 감정


def e2v_full(y):
    """emotion2vec 9개 감정 점수 {영어 라벨: 점수}."""
    res = emotion.load_e2v().generate(np.asarray(y, np.float32), granularity="utterance",
                                      extract_embedding=False, disable_pbar=True)[0]
    return {lab.split("/")[-1].strip().lower(): float(s) for lab, s in zip(res["labels"], res["scores"])}


def featurize(y, baseline, text=None):
    y = P.trim_silence(y, 16000)
    text = text if text is not None else stt.transcribe(y)
    d = P.delta(P.extract(y, text=text), baseline)
    return d, e2v_full(y), text


def vec(d, e, keys):
    """분류기 입력 = emotion2vec 9개 점수(keys 순서 고정) + 운율 변화량 4개."""
    return np.array([e.get(k, 0.0) for k in keys] +
                    [d["pitch_st"] / 3, d["pitch_var"] - 1, d["energy_db"] / 6, d["rate"] - 1])


def e4(e):
    s = {k: e.get(k, 0.0) for k in EMOS}
    t = sum(s.values()) or 1
    return {k: v / t for k, v in s.items()}


def report(name, preds, rows):
    conf = defaultdict(Counter)
    for r, p in zip(rows, preds):
        conf[r["label"]][p] += 1
    acc = np.mean([r["label"] == p for r, p in zip(rows, preds)])
    com = [r["label"] == p for r, p in zip(rows, preds) if r["common"]]
    print(f"{name:34s} 정확도 {acc*100:5.1f}%   (공통 문장 1~5만: {np.mean(com)*100 if com else 0:5.1f}%)")
    print("      " + "  ".join(f"{k}:{conf[k][k]}/{sum(conf[k].values())}" for k in EMOS if k in conf))
    return acc


def load_test(folder, baseline):
    test = []
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if os.path.isfile(f))
    for f in files:
        stem = unicodedata.normalize("NFC", Path(f).stem).lower()
        label = KO.get(stem[:1], stem.split("_")[0])  # 평온1.m4a / neutral_01.wav 둘 다 지원
        if label not in EMOS:
            continue
        try:
            y = audio.load(f, 16000)
        except Exception as ex:
            print("읽기 실패:", f, ex)
            continue
        if len(y) < 8000:
            continue
        num = "".join(ch for ch in stem if ch.isdigit())
        d, e, text = featurize(y, baseline)
        test.append({"file": Path(f).name, "label": label, "common": num.isdigit() and int(num) <= 5,
                     "d": d, "e": e, "text": text})
    return test


def load_enroll_segments(prof):
    """등록 음성을 3초 조각(1.5초 간격)으로 잘라 학습 데이터로."""
    train = []
    for f in sorted(glob.glob(str(config.PROFILE_DIR / prof.name / "clips" / "*.wav"))):
        label = Path(f).stem.split("_")[0]
        y = audio.load(f, 16000)
        n, hop = 48000, 24000
        for i in range(0, max(1, len(y) - n // 2), hop):
            seg = y[i:i + n]
            if len(seg) < n * 0.6 or np.sqrt(np.mean(seg ** 2)) < 0.005:
                continue
            d, e, _ = featurize(seg, prof.baseline)
            train.append({"label": label, "d": d, "e": e})
    return train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="test_wavs")
    ap.add_argument("--profile", default=None, help="기본: 첫 번째 프로필")
    a = ap.parse_args()

    prof = Profile(a.profile or list_profiles()[0]["name"])
    test = load_test(a.dir, prof.baseline)
    print(f"시험 녹음 {len(test)}개 · 감정별 {dict(Counter(r['label'] for r in test))}\n")

    print("A. 사전 학습만 (추가 학습 없음)")
    report("규칙(prosody)", [emotion.top(emotion.from_prosody(r["d"]))[0] for r in test], test)
    report("emotion2vec", [emotion.top(e4(r["e"]))[0] for r in test], test)
    report("혼합 w=0.6 (현재 서버 설정)",
           [emotion.top(emotion.mix(e4(r["e"]), emotion.from_prosody(r["d"]), 0.6))[0] for r in test], test)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    # ---------- B. 등록 음성으로 학습 ----------
    train = load_enroll_segments(prof)
    print(f"\nB. 화자 맞춤 — 등록 음성 조각 {len(train)}개로 학습 → 시험 녹음으로 평가")
    keys = sorted((train or test)[0]["e"])
    Xtr = np.array([vec(r["d"], r["e"], keys) for r in train])
    ytr = [r["label"] for r in train]
    Xte = np.array([vec(r["d"], r["e"], keys) for r in test])
    for C in (0.3, 1.0, 3.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        report(f"맞춤 판별기 C={C}", list(clf.predict(Xte)), test)

    # ---------- C. 시험 녹음 자체로 교차검증 ----------
    print("\nC. 화자 맞춤 상한선 — 시험 녹음 5겹 교차검증 (본인 라벨 녹음이 ~50개 있을 때)")
    yte = np.array([r["label"] for r in test])
    k = min(5, min(Counter(yte).values()))
    if k >= 2:
        for C in (0.3, 1.0, 3.0):
            pred = np.empty(len(test), dtype=object)
            for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(Xte, yte):
                pred[te] = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(
                    Xte[tr], yte[tr]).predict(Xte[te])
            report(f"교차검증 C={C}", list(pred), test)

    print("\n인식된 문장 예시:")
    for r in test[:4]:
        print(f"  {r['file']}: {r['text']}")


if __name__ == "__main__":
    main()
