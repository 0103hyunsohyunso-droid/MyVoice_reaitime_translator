"""앱에서 만든 목소리(test2, test3, …)를 데모 점검(scripts/demo_check.py)처럼 나란히 들어 보기 (12-07, Pod GPU, 사람마다 약 1분).

왜: 휴대폰으로 만든 test3가 앱에서는 덜 닮게 들렸는데, 같은 목소리를 같은 영어로 바꿔서 진짜 목소리 옆에 두고
    들어 봐야 '목소리를 덜 맞춘 것'인지 '휴대폰으로 듣는 조건 탓'인지 가릴 수 있다.
무엇을: 프로필마다 등록 녹음 중 평온(진짜 목소리) · 맞추기 전 영어 · 맞춘 뒤 영어(앱이 실제로 불러 쓰는 목소리, app.live.new_vc)
    를 만든다. 영어는 demo_check 와 같은 Gemini 영어 3문장, 변환 설정도 앱과 같다(app.live._vc_params).
채점: 사용자는 녹음이 등록한 1분뿐이라 정답이 등록 녹음 자체 (WavLM·ECAPA 평균과의 코사인 ×100).
    안 쓴 녹음과 비교하는 demo_check 보다 2점쯤 후하다 (zeroth_149: 87.0 vs 85.1).

  python scripts/app_check.py test4,test5     # 이 프로필들
  python scripts/app_check.py                 # 'test'로 시작하는 프로필 중 아직 안 한 것 전부
  python scripts/app_check.py --redo test3    # 이미 한 것도 다시

결과: out/app_check/<이름>/{real,before,en}.wav · out/app_check/source.wav · out/app_check/results.json (있던 결과와 합침)
Mac 에서 한 번에 (Pod에서 돌리고 → 가져와서 → 페이지 만들고 → 열기): bash scripts/app_check.sh <포트> <IP> [이름들]
목소리 녹음은 생체 정보라 out/app_check/ 는 git 에서 빠져 있다."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "out" / "app_check"


def natural(s: str):
    """test2 < test10 처럼 숫자를 숫자로 정렬."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="?", default="", help="쉼표로 구분한 프로필 이름 (비우면 test* 중 안 한 것)")
    ap.add_argument("--redo", action="store_true", help="이미 결과가 있어도 다시 만듦")
    a = ap.parse_args()

    import librosa
    import numpy as np
    import soundfile as sf

    from app import live
    from demo_check import SRC, convert_only, unit
    from pipeline import profile as prof
    from pipeline import voice_learn as VL
    from pipeline.speaker_verify import emb_ecapa, emb_wavlm
    from pipeline.vc_stream import StreamVC

    OUT.mkdir(parents=True, exist_ok=True)
    rp = OUT / "results.json"
    res = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    if a.names:
        names = [n.strip() for n in a.names.split(",") if n.strip()]
    else:
        base = prof.profile_dir("x").parent
        names = sorted([p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("test")], key=natural)
    if not a.redo:
        skip = [n for n in names if n in res]
        names = [n for n in names if n not in res]
        if skip:
            print(f"[app_check] 이미 한 것 건너뜀: {', '.join(skip)} (다시 하려면 --redo)", flush=True)
    if not names:
        print("[app_check] 새로 할 프로필이 없어요", flush=True)
        return

    srcs = [sf.read(s, dtype="float32") for s in SRC]
    if not (OUT / "source.wav").exists():
        sr0 = srcs[0][1]
        parts = []
        for y, sr in srcs:
            parts += [y, np.zeros(int(0.4 * sr), np.float32)]
        sf.write(OUT / "source.wav", np.concatenate(parts), sr0)

    for name in names:
        clips = sorted((prof.profile_dir(name) / "clips").glob("*.wav"))
        if not clips:
            print(f"[app_check] {name}: 등록 녹음이 없어서 건너뜀", flush=True)
            continue
        st = VL.tune_state(name)
        if not st.get("ready"):
            print(f"[app_check] {name}: 아직 맞추기 전이라 건너뜀 (상태 {st.get('status')})", flush=True)
            continue
        t0 = time.time()
        o = OUT / name
        o.mkdir(parents=True, exist_ok=True)
        ys = [librosa.load(c, sr=16000)[0] for c in clips]
        cw = unit(np.mean([unit(emb_wavlm(y)) for y in ys], 0))
        ce = unit(np.mean([unit(emb_ecapa(y)) for y in ys], 0))
        neu = [c for c in clips if c.stem.startswith("neutral")] or clips
        real, rsr = librosa.load(neu[0], sr=None)
        sf.write(o / "real.wav", real, rsr)
        f0 = librosa.pyin(librosa.resample(real, orig_sr=rsr, target_sr=16000), fmin=60, fmax=400, sr=16000)[0]

        def run(vc, fn):
            w = convert_only(vc, srcs)
            sf.write(o / fn, w, vc.sr)
            w16 = librosa.resample(w, orig_sr=vc.sr, target_sr=16000)
            return {"wavlm": round(float(unit(emb_wavlm(w16)) @ cw) * 100, 1),
                    "ecapa": round(float(unit(emb_ecapa(w16)) @ ce) * 100, 1)}

        ck, cfg, ref, _, _ = live._voice(name)
        vc0 = StreamVC(ck, cfg, ref, params=live._vc_params(), models=live._get_models(ck, cfg))
        before = run(vc0, "before.wav")
        del vc0
        vc, kind = live.new_vc(name)
        after = run(vc, "en.wav")
        del vc
        tune = VL._read(name).get("enroll_tune") or {}
        res[name] = {"before": before, "after": after, "kind": kind,
                     "enroll_s": round(sum(len(y) for y in ys) / 16000), "clips": len(clips),
                     "ref_s": round(sf.info(ref).duration, 1), "pitch_hz": round(float(np.nanmedian(f0))),
                     "tune_status": tune.get("status"), "tune_s": tune.get("took_s"),
                     "at": time.strftime("%Y-%m-%d %H:%M")}
        rp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")   # 하나 끝날 때마다 저장
        print(f"[app_check] {name}: WavLM {before['wavlm']} → {after['wavlm']} · 높이 {res[name]['pitch_hz']} Hz"
              f" · 녹음 {res[name]['enroll_s']}초 · {kind} ({time.time() - t0:.0f}초)", flush=True)


if __name__ == "__main__":
    main()
