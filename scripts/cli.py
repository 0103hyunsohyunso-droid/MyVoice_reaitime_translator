"""브라우저 없이 파일로 실험하는 CLI (보고서용 수치 측정에 사용).

등록:  python scripts/cli.py enroll --name 이현서 --neutral n1.wav --happy h1.wav
번역:  python scripts/cli.py run --name 이현서 --wav input.wav --out out.wav [--no-transfer] [--eval]
일괄:  python scripts/cli.py batch --name 이현서 --dir test_wavs/ --csv result.csv   (감정 반영 켬/끔 비교)
"""
import argparse
import csv
import json
from pathlib import Path

import librosa
import soundfile as sf

from pipeline import config, profile


def cmd_enroll(a):
    for emo in config.EMOTIONS:
        for p in getattr(a, emo) or []:
            y, sr = librosa.load(p, sr=None, mono=True)
            print("저장:", profile.save_clip(a.name, emo, y, sr))
    meta = profile.build(a.name)
    print(json.dumps({k: meta[k] for k in ("emotions", "baseline")}, ensure_ascii=False, indent=1))


def _run(eng, a, path, transfer):
    y, _ = librosa.load(path, sr=config.SAMPLE_RATE, mono=True)
    return eng.process(y, profile.profile_dir(a.name).name, emotion_transfer=transfer, evaluate=a.eval)


def cmd_run(a):
    from pipeline.engine import Engine
    r = _run(Engine(), a, a.wav, not a.no_transfer)
    sf.write(a.out, r.pop("wav"), config.TTS_SAMPLE_RATE)
    print(json.dumps(r, ensure_ascii=False, indent=1))


def cmd_batch(a):
    from pipeline.engine import Engine
    eng, rows = Engine(), []
    a.eval = True
    out_dir = Path(a.dir) / "out"
    out_dir.mkdir(exist_ok=True)
    for p in sorted(Path(a.dir).glob("*.wav")):
        for transfer in (False, True):
            r = _run(eng, a, p, transfer)
            sf.write(out_dir / f"{p.stem}_{'on' if transfer else 'off'}.wav", r.pop("wav"), config.TTS_SAMPLE_RATE)
            # 파일명 앞부분을 정답 감정으로 사용 (예: happy_01.wav)
            label = p.stem.split("_")[0] if p.stem.split("_")[0] in config.EMOTIONS else ""
            rows.append({"file": p.name, "label": label, "transfer": transfer, "text": r["text"],
                         "translation": r["translation"], "in_emotion": r["emotion"],
                         "out_emotion": r.get("out_emotion"), "speaker_similarity": r.get("speaker_similarity"),
                         **r["timings"]})
            print(rows[-1])
    with open(a.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("저장:", a.csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("enroll", help="등록 음성 파일로 프로필 만들기")
    e.add_argument("--name", required=True)
    for emo in config.EMOTIONS:
        e.add_argument(f"--{emo}", nargs="*")
    r = sp.add_parser("run", help="음성 파일 1개 번역·합성")
    r.add_argument("--name", required=True)
    r.add_argument("--wav", required=True)
    r.add_argument("--out", default="out.wav")
    r.add_argument("--no-transfer", action="store_true")
    r.add_argument("--eval", action="store_true")
    b = sp.add_parser("batch", help="폴더 전체를 감정 반영 켬/끔으로 비교 → CSV")
    b.add_argument("--name", required=True)
    b.add_argument("--dir", required=True)
    b.add_argument("--csv", default="result.csv")
    a = ap.parse_args()
    {"enroll": cmd_enroll, "run": cmd_run, "batch": cmd_batch}[a.cmd](a)


if __name__ == "__main__":
    main()
