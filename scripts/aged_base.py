"""나이 든 목소리로 기본 Seed-VC 모델을 이어 학습하기 (12-06, '방법 2').

왜: 시험대에서 ears_p021(영어 여성 66–75세)만 변환하면 젊게 들림. 숨소리를 섞어도(신호 처리) 안 늙어 보임
    → 모델이 '나이 든 목소리 결'을 만들어 본 적이 거의 없어서라고 보고, 60대 이상 목소리를 더 보여 준다.

  python scripts/aged_base.py prep  [--out /root/aged_data] [--ko-min 240]   # 자료 고르기 → 22.05 kHz wav (30초 넘는 건 12초씩)
  python scripts/aged_base.py train [--steps 3000 --batch 8 --lr 1e-4]   # 기본 가중치에서 시작해 이어 학습

자료 (모두 data/bank 에 이미 받아 둔 공개 자료):
  GLOBE 60·70대 (Common Voice 낭독, CC0) — 잡음 적은 것(신호대잡음 20 dB 이상)만
  EARS 56세 이상 (CC BY-NC 4.0) — 평소 말투(_regular)·자유 발화만 (속삭임·빠르게 등 빼고)
  CREMA-D 56세 이상 (ODbL) — '평온(neutral)' 문장만
  (선택) Zeroth 한국어 train 화자 — 영어로만 배우면 한국어 목소리를 잊어서 섞음 (--ko-min)
시험대 20명(ref_tune_exp.PANEL: ears_p021·ears_p065·zeroth test 10명 포함)은 절대 넣지 않음 — 넣으면 시험이 아니게 됨.
결과 가중치는 /root (컨테이너 디스크) 에 둠: 볼륨이 거의 꽉 참. 고른 것만 나중에 볼륨으로 옮김.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import runpy
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import ref_tune_exp as R  # noqa: E402

SR = 22050
CHUNK_S, LONG_S, MIN_S = 12.0, 20.0, 2.0
GLOBE_AGES = ("sixties", "seventies", "eighties", "nineties")
EARS_AGES = ("56-65", "66-75", "76-85")
GLOBE_SNR = 20.0


def pick_ko(minutes: float) -> list[tuple[Path, str]]:
    """한국어 섞기 (Zeroth train 화자 105명에서 고르게). 영어로만 배우면 한국어 참조를 흉내 내는 힘을 잊음
    (12-06 aged_v2: 한국어 10명 WavLM 91.6 → 75.4). 시험대 화자(test 쪽)는 넣지 않음."""
    import soundfile as sf
    d = R.BANK_ROOT / "zeroth"
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    spks = sorted(k for k, v in meta.items() if v["split"] == "train" and k not in R.PANEL)
    per, out = minutes * 60 / len(spks), []
    for spk in spks:
        tot = 0.0
        for f in R.clips_of(d / spk):
            if tot >= per:
                break
            out.append((f, spk))
            tot += sf.info(str(f)).duration
    return out


def pick(ko_min: float = 0.0) -> tuple[list[tuple[Path, str]], dict]:
    """(파일, 화자) 목록 + 어떤 화자를 왜 넣고 뺐는지."""
    panel = set(R.PANEL)
    files, info = [], {"excluded_panel": [], "speakers": {}}
    for src in ("globe", "ears", "cremad"):
        d = R.BANK_ROOT / src
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        rows = list(csv.DictReader(open(d / "clips.csv", encoding="utf-8")))
        for spk, m in meta.items():
            age = str(m.get("age") or "")
            old = (age in GLOBE_AGES if src == "globe" else age in EARS_AGES if src == "ears"
                   else age.isdigit() and int(age) >= 56)
            if not old:
                continue
            if spk in panel:
                info["excluded_panel"].append(spk)
                continue
            if src == "globe":
                fs = [d / r["file"] for r in rows if r["speaker"] == spk and float(r["snr_db"] or 0) >= GLOBE_SNR]
            elif src == "cremad":                                 # 문장 번호가 style 칸에 있어서 감정으로만 거름
                fs = [d / r["file"] for r in rows if r["speaker"] == spk and r["emotion"] == "neutral"]
            else:
                fs = R.clips_of(d / spk)                          # 평소 말투·자유 발화만 (시험대와 같은 규칙)
            if fs:
                files += [(f, spk) for f in fs]
                info["speakers"][spk] = {"age": age, "gender": m.get("gender"), "clips": len(fs)}
    if ko_min > 0:
        ko = pick_ko(ko_min)
        files += ko
        for f, spk in ko:
            info["speakers"].setdefault(spk, {"age": None, "gender": None, "clips": 0})["clips"] += 1
    return files, info


def _one(job):
    import librosa
    import numpy as np
    import soundfile as sf
    f, spk, out = job
    y, _ = librosa.load(f, sr=SR, mono=True)
    if len(y) < MIN_S * SR:
        return spk, 0.0, 0
    pieces = [y] if len(y) <= LONG_S * SR else [y[i:i + int(CHUNK_S * SR)] for i in range(0, len(y), int(CHUNK_S * SR))]
    tot, n = 0.0, 0
    for k, p in enumerate(pieces):
        if len(p) < MIN_S * SR:
            continue
        rms = float(np.sqrt(np.mean(p ** 2)) + 1e-9)
        p = p * min(0.05 / rms, 0.95 / (float(np.abs(p).max()) + 1e-9))   # 크기만 맞춤 (−26 dBFS 근처, 찢어짐 없게)
        sf.write(out / f"{spk}__{f.stem}_{k:02d}.wav", p.astype(np.float32), SR)
        tot += len(p) / SR
        n += 1
    return spk, tot, n


def prep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files, info = pick(a.ko_min)
    print(f"[aged] 고른 파일 {len(files)}개, 화자 {len(info['speakers'])}명 · 시험대라서 뺀 화자: {info['excluded_panel']}", flush=True)
    sec, cnt = defaultdict(float), defaultdict(int)
    with Pool(a.jobs) as pool:
        for i, (spk, s, n) in enumerate(pool.imap_unordered(_one, [(f, spk, out) for f, spk in files], chunksize=8)):
            sec[spk] += s
            cnt[spk] += n
            if i % 500 == 0:
                print(f"[aged] {i}/{len(files)}", flush=True)
    by_src = defaultdict(float)
    for spk, s in sec.items():
        info["speakers"][spk]["seconds"] = round(s, 1)
        by_src[spk.split("_")[0]] += s
    info["minutes_by_source"] = {k: round(v / 60, 1) for k, v in by_src.items()}
    info["minutes_total"] = round(sum(sec.values()) / 60, 1)
    info["pieces"] = sum(cnt.values())
    (out / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps({k: info[k] for k in ("minutes_by_source", "minutes_total", "pieces", "excluded_panel")},
                     ensure_ascii=False), flush=True)


def train(a):
    from pipeline.vc_stream import _stub_dac
    from pipeline.vc_train import SEEDVC_DIR
    run_dir = Path(a.runs_root) / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    link = SEEDVC_DIR / "runs" / a.run                # train.py 는 ./runs/<이름> 에 저장 → /root 로 연결
    if not link.exists():
        link.symlink_to(run_dir)
    os.environ.setdefault("HF_HUB_CACHE", str(SEEDVC_DIR / "checkpoints" / "hf_cache"))
    sys.path.insert(0, str(SEEDVC_DIR))
    _stub_dac()
    os.chdir(SEEDVC_DIR)
    # --pretrained-ckpt 를 안 주면 설정 파일의 기본 가중치(Plachta/Seed-VC DiT_uvit_tat_xlsr_ema)에서 시작
    sys.argv = ["train.py", "--config", "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml",
                "--dataset-dir", str(a.data), "--run-name", a.run, "--batch-size", str(a.batch),
                "--max-steps", str(a.steps), "--save-every", str(a.save_every), "--num-workers", str(a.workers)]
    if a.init:
        sys.argv += ["--pretrained-ckpt", a.init]
    script = "train.py"
    if a.lr:                                          # train.py 는 학습 속도가 1e-5 로 박혀 있음 → 고친 사본으로 실행
        src = (SEEDVC_DIR / "train.py").read_text(encoding="utf-8")
        assert '"base_lr": 0.00001,' in src
        script = str(run_dir / "train_lr.py")
        Path(script).write_text(src.replace('"base_lr": 0.00001,', f'"base_lr": {a.lr},'), encoding="utf-8")
        print(f"[aged] 학습 속도 {a.lr} (기본 1e-05)", flush=True)
    runpy.run_path(script, run_name="__main__")
    print(f"[aged] 끝: {run_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", default="/root/aged_data")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--ko-min", type=float, default=0.0, help="한국어(Zeroth train) 섞을 분량, 분 (12-06: 240)")
    t = sub.add_parser("train")
    t.add_argument("--data", default="/root/aged_data")
    t.add_argument("--runs-root", default="/root/aged_runs")
    t.add_argument("--run", default="aged_v1")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--init", default="", help="이어 시작할 가중치 (없으면 기본 Seed-VC)")
    t.add_argument("--lr", type=float, default=0.0, help="학습 속도 (0 = Seed-VC 기본 1e-5). 12-06 1e-5·3000단계는 가중치 0.3%%만 바뀜")
    a = ap.parse_args()
    prep(a) if a.cmd == "prep" else train(a)


if __name__ == "__main__":
    main()
