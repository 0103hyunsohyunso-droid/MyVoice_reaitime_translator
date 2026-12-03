"""녹음 블록 파일(A1.m4a, B7.m4a, T1.m4a …) → 문장 단위 학습 데이터.

  1) 침묵(문장 사이 1초 쉼)을 기준으로 자름 → 너무 긴 조각은 가장 긴 쉼에서 다시 자름
  2) 조각마다 Whisper로 받아쓰기 (A1·A2·B* = 한국어, A3·C* = 영어, T* = 자동 감지)
     → data/script.txt 대본 문장으로 교정 (숫자 표기·오인식 수정)
  3) 22.05 kHz 모노 wav + coqui 형식 메타데이터(audio_file|text|speaker_name)로 저장

출력 (data/corpus/<이름>/):
  wavs/A1_003.wav …
  clips.csv            : 모든 조각 (file|text|lang|block|dur)
  train_ko.csv / train_en.csv / val_ko.csv / val_en.csv : 파인튜닝용 (T 블록 제외)
  test.csv             : T 블록 (평가 전용, 학습에 절대 안 씀)

실행: python scripts/prep_corpus.py [--src voice_corpus] [--name hyunseo]   (1~2분)
"""
import argparse
import csv
import glob
import os
import random
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from pipeline import audio, config, stt
from pipeline.corpus import corpus_dir

SR_IN, SR_OUT = 16000, 22050
MIN_S, MAX_S = 1.0, 11.0          # XTTS 학습 최대 길이 ≈ 11.6초
GAP_S = 0.45                      # 이보다 짧은 쉼은 문장 안의 쉼으로 보고 이어 붙임


def block_lang(block):
    b = block.upper()
    if b.startswith("A3") or b.startswith("C"):
        return "en"
    if b.startswith("T"):
        return None  # 자동 감지
    return "ko"


def split_regions(y, sr):
    """침묵 기준으로 [시작, 끝] 샘플 구간 목록."""
    iv = librosa.effects.split(y, top_db=35, frame_length=1024, hop_length=256)
    merged = []
    for s, e in iv:
        if merged and (s - merged[-1][1]) < GAP_S * sr:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        out.extend(_cut_long(y, sr, s, e))
    return [(s, e) for s, e in out if (e - s) >= MIN_S * sr]


def _cut_long(y, sr, s, e):
    if (e - s) <= MAX_S * sr:
        return [(s, e)]
    seg = y[s:e]
    iv = librosa.effects.split(seg, top_db=28, frame_length=1024, hop_length=256)
    if len(iv) < 2:  # 쉼이 없으면 그냥 버림 (학습에 너무 긺)
        return []
    gaps = [(iv[i + 1][0] - iv[i][1], i) for i in range(len(iv) - 1)]
    _, i = max(gaps)
    mid = s + (iv[i][1] + iv[i + 1][0]) // 2
    return _cut_long(y, sr, s, mid) + _cut_long(y, sr, mid, e)


def transcribe(y16, lang):
    m = stt.load()
    segs, info = m.transcribe(np.asarray(y16, np.float32), language=lang, beam_size=5,
                              vad_filter=False, condition_on_previous_text=False)
    text = " ".join(s.text.strip() for s in segs).strip()
    return text, (lang or info.language)


def load_script(path):
    """대본 파일(# A1 같은 블록 머리말 + 한 줄에 한 문장) → {블록: [문장]}."""
    out, cur = {}, "?"
    if not path or not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("#"):
            cur = line[1:].strip().upper()
        elif line:
            out.setdefault(cur, []).append(line)
    return out


def _norm(s):
    return re.sub(r"[\W_]+", "", s.lower())


def snap(text, block, script):
    """Whisper 결과를 대본 문장으로 교정 (숫자 표기·오인식 수정). 부분 읽기(재녹음 조각)는 그대로 둔다."""
    cands = script.get(block) or [c for v in script.values() for c in v]
    a = _norm(text)
    best, br = None, 0.0
    for c in cands:
        r = SequenceMatcher(None, a, _norm(c)).ratio()
        if r > br:
            best, br = c, r
    if best and br >= 0.6 and 0.75 <= len(a) / max(1, len(_norm(best))) <= 1.33:
        return best, br
    return text, br


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(config.ROOT / "voice_corpus"), help="녹음 블록 파일 폴더")
    ap.add_argument("--name", default="hyunseo")
    ap.add_argument("--out", default=None, help="기본: data/corpus/<name>")
    ap.add_argument("--val", type=float, default=0.08)
    ap.add_argument("--script", default=str(config.ROOT / "data" / "script.txt"))
    a = ap.parse_args()

    out = Path(a.out) if a.out else corpus_dir(a.name)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    script = load_script(a.script)
    files = sorted(f for f in glob.glob(os.path.join(a.src, "*")) if os.path.isfile(f))

    rows = []
    for f in files:
        block = unicodedata.normalize("NFC", Path(f).stem).strip().upper()
        if not block[:1] in "ABCT":
            continue
        y = audio.load(f, SR_OUT)
        y = y / (np.abs(y).max() + 1e-9) * 0.9
        regions = split_regions(y, SR_OUT)
        lang = block_lang(block)
        n_ok = 0
        for k, (s, e) in enumerate(regions):
            pad = int(0.08 * SR_OUT)
            seg = y[max(0, s - pad): min(len(y), e + pad)]
            y16 = librosa.resample(seg, orig_sr=SR_OUT, target_sr=SR_IN)
            asr, lg = transcribe(y16, lang)
            if len(asr) < 2 or lg not in ("ko", "en"):
                continue
            text, score = snap(asr, block, script)
            name = f"{block}_{k:03d}.wav"
            sf.write(out / "wavs" / name, seg, SR_OUT, subtype="PCM_16")
            rows.append({"file": f"wavs/{name}", "text": text, "lang": lg, "block": block,
                         "dur": round(len(seg) / SR_OUT, 2), "asr": asr, "match": round(score, 2)})
            n_ok += 1
        print(f"{block}: {n_ok}개 문장 · {sum(r['dur'] for r in rows if r['block'] == block) / 60:.1f}분")

    with open(out / "clips.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "text", "lang", "block", "dur", "match", "asr"], delimiter="|")
        w.writeheader()
        w.writerows(rows)

    random.seed(0)
    train = [r for r in rows if not r["block"].startswith("T")]
    test = [r for r in rows if r["block"].startswith("T")]
    for lg in ("ko", "en"):
        sub = [r for r in train if r["lang"] == lg]
        random.shuffle(sub)
        nv = max(1, int(len(sub) * a.val)) if len(sub) >= 10 else 0
        for fname, part in ((f"val_{lg}.csv", sub[:nv]), (f"train_{lg}.csv", sub[nv:])):
            write_coqui(out / fname, part, a.name)
    write_coqui(out / "test.csv", test, a.name, with_lang=True)

    mins = lambda rs: sum(r["dur"] for r in rs) / 60  # noqa: E731
    print(f"\n학습용 {len(train)}문장 ({mins(train):.1f}분: 한국어 {mins([r for r in train if r['lang'] == 'ko']):.1f} · "
          f"영어 {mins([r for r in train if r['lang'] == 'en']):.1f}) · 평가용 T {len(test)}문장")
    print("저장:", out)


def write_coqui(path, rows, speaker, with_lang=False):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("audio_file|text|speaker_name" + ("|language" if with_lang else "") + "\n")
        for r in rows:
            t = r["text"].replace("|", " ")
            fh.write(f"{r['file']}|{t}|{speaker}" + (f"|{r['lang']}" if with_lang else "") + "\n")


if __name__ == "__main__":
    main()
