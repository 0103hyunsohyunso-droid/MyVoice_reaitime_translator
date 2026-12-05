"""공개 음성 자료(data/bank)의 한 사람으로 앱의 '시험용 기본 목소리' 만들기 (Pod 에서 실행).

왜: 내 목소리로만 시험하면 변환이 잘 되는지 판단하기 어렵다. 녹음 공개에 동의한 다른 사람의 목소리로
    실시간 통역을 해 보고, 앱의 '진짜 목소리 듣기'(학습에 안 쓴 그 사람의 실제 녹음)와 바로 비교한다.
    (실존 유명인 목소리는 본인 동의가 없어서 쓰지 않는다 — 12-05 결정)

  python scripts/make_preset_voice.py --speaker expresso_ex03 --name 시험용_영어남성 \\
      --label "시험용 목소리 · 영어 남성" --minutes 30 --steps 2000

profiles/<이름>/ 에 만드는 것
  clips/neutral_0.wav, happy_0.wav, sad_0.wav   등록 녹음 대신 (각 약 20초, 문체가 맞는 문장들)
  daily/*.wav     학습 자료 --minutes 분량 (평소·기쁨·슬픔·당황 문체를 고르게, 크기 맞춤)
                  → pipeline.vc_train 이 5개 중 4개로 학습·참조 조절, 1개로 채점하고 가장 나은 설정을 voice.json 에
  sample.wav      앱의 '진짜 목소리 듣기' (학습·채점·참조 어디에도 안 쓴 문장)
  preset.json     {"preset": true, label, source, license, train_minutes, ...} → /api/profiles 에 같이 나감
이 목소리는 앱에서 골라도 사용자 목소리를 모으지 않는다 (app.live.learn_target, 앱의 learnOn).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import config  # noqa: E402
from pipeline import profile as prof  # noqa: E402
from pipeline import voice_learn as VL  # noqa: E402

TRAIN_STYLES = ("default", "happy", "sad", "confused")     # 속삭임·웃음은 음색을 흐려서 뺌
CLIP_STYLES = {"neutral": "default", "happy": "happy", "sad": "sad"}
CLIP_S, SAMPLE_S = 20.0, 12.0


def _load(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(path, dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr


def _concat(rows, bank: Path, seconds: float) -> tuple[np.ndarray, int, list]:
    ys, used, tot, sr = [], [], 0.0, None
    for r in rows:
        y, sr = _load(bank / r["file"])
        ys += [y, np.zeros(int(0.3 * sr), np.float32)]
        used.append(r)
        tot += len(y) / sr
        if tot >= seconds:
            break
    return np.concatenate(ys), sr, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True, help="data/bank/<자료>/clips.csv 의 speaker (예: expresso_ex03)")
    ap.add_argument("--name", required=True, help="프로필 폴더 이름")
    ap.add_argument("--label", required=True, help="앱에 보일 이름")
    ap.add_argument("--minutes", type=float, default=30.0, help="학습 자료 분량(분). 이 중 4/5 로 학습")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true", help="파일만 만들고 학습은 안 함")
    a = ap.parse_args()

    bank = config.ROOT / "data" / "bank" / a.speaker.split("_")[0]
    rows = [r for r in csv.DictReader(open(bank / "clips.csv", encoding="utf-8")) if r["speaker"] == a.speaker
            and 1.5 <= float(r["seconds"]) <= 12 and float(r["snr_db"] or 0) >= 25]
    if not rows:
        raise SystemExit(f"{a.speaker} 의 녹음이 없어요 ({bank}/clips.csv)")
    random.Random(a.seed).shuffle(rows)
    by = {s: [r for r in rows if r["emotion"] == s] for s in TRAIN_STYLES}

    d = prof.profile_dir(a.name)
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"이미 있는 프로필이에요: {d} (지우고 다시 실행)")
    (d / "clips").mkdir(parents=True)
    (d / "daily").mkdir()

    taken = set()
    for emo, style in CLIP_STYLES.items():                  # 등록 녹음 대신
        y, sr, used = _concat(by[style], bank, CLIP_S)
        yn = VL.normalize(y, sr)                            # 앱 등록과 같게: 크기 맞춰 저장 + 키운 양 기록
        prof.save_clip(a.name, emo, yn, sr, gain_db=VL.quality(yn, sr)["speech_db"] - VL.quality(y, sr)["speech_db"])
        taken |= {r["file"] for r in used}
        by[style] = [r for r in by[style] if r["file"] not in taken]
    y, sr, used = _concat(by["default"], bank, SAMPLE_S)    # 진짜 목소리 듣기
    sf.write(d / "sample.wav", y, sr)
    by["default"] = by["default"][len(used):]

    total, i, n = 0.0, 0, 0                                 # 학습 자료: 문체를 돌아가며 하나씩
    while total < a.minutes * 60 and any(by.values()):
        s = TRAIN_STYLES[i % len(TRAIN_STYLES)]
        i += 1
        if not by[s]:
            continue
        r = by[s].pop()
        y, sr = _load(bank / r["file"])
        sf.write(d / "daily" / f"{Path(r['file']).stem}.wav", VL.normalize(y, sr), sr)
        total += len(y) / sr
        n += 1
    daily = sorted((d / "daily").glob("*.wav"))
    held = [c for c in daily if zlib.crc32(c.name.encode()) % 5 == 0] if len(daily) >= 10 else []  # vc_train 과 같은 규칙
    fit_s = sum(sf.info(c).duration for c in daily if c not in held) + sf.info(d / "clips" / "neutral_0.wav").duration
    attribution = (bank / "ATTRIBUTION.txt").read_text(encoding="utf-8").splitlines()[0] if (bank / "ATTRIBUTION.txt").exists() else ""
    meta = {"preset": True, "label": a.label, "speaker": a.speaker, "source": attribution,
            "license": "CC BY-NC 4.0" if "NC" in attribution else "", "sample": "sample.wav",
            "data_minutes": round(total / 60, 1), "train_minutes": round(fit_s / 60, 1),
            "check_minutes": round(sum(sf.info(c).duration for c in held) / 60, 1),
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    (d / "preset.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    st = VL._read(a.name)                                   # 학습 기록에 쓰이는 '모은 목소리' 분량
    st.update(seconds=round(total, 1), clips=n)
    VL._write(a.name, st)
    print(f"[preset] '{a.name}': 학습 자료 {n}개 {total / 60:.1f}분 → 학습 {meta['train_minutes']}분 · 채점 {meta['check_minutes']}분",
          flush=True)
    if a.skip_train:
        return

    py = sys.executable
    subprocess.run([py, "-c", f"from pipeline import profile; profile.build({a.name!r})"], cwd=ROOT, check=True)
    print("[preset] XTTS 프로필 만듦 (문장 단위 통역용)", flush=True)
    subprocess.run([py, "-m", "pipeline.vc_train", "--profile", a.name, "--steps", str(a.steps)], cwd=ROOT, check=True)
    vj = d / "voice.json"
    if vj.exists():
        v = json.loads(vj.read_text(encoding="utf-8"))
        meta.update(chosen=v.get("kind"), score=v.get("score"), score_wavlm=v.get("score_wavlm"), steps=a.steps)
        (d / "preset.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[preset] 실시간 변환 설정: {v.get('kind')} (점수 {v.get('score')})", flush=True)


if __name__ == "__main__":
    main()
