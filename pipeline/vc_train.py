"""모은 내 목소리로 Seed-VC 학습 → '더 나을 때만' 교체 (서버가 백그라운드로 실행: pipeline.voice_learn).

  python -m pipeline.vc_train --profile <이름> [--steps 500]

순서
  1. 학습 데이터 = profiles/<이름>/daily/*.wav (동시통역 중 모은 깨끗한 내 목소리, 크기 맞춤)
                 + 등록 녹음 중 평온(크기 맞춤)
  2. 기본 Seed-VC 에서 500단계 학습 (4090 에서 약 1분. 실험: 깨끗한 한국어 1분 → 42.0% → 65.4%)
  3. 공정한 비교: '그 사람이 앱으로 녹음한 목소리'(모은 목소리)의 ECAPA 평균에 얼마나 가까운지로 채점
     모은 목소리 5개 중 1개는 학습·참조에 쓰지 않고 채점에만 씀 (10개 미만이면 전부로 채점)
     - 같은 영어 문장 N개(Gemini 영어 소리)를 후보마다 실시간 방식 그대로 변환, 같은 무작위값
     - 후보: 지금 쓰는 설정 · 기본 모델+모은 목소리 참조 · 새 학습 모델+모은 목소리 참조
     (코퍼스 녹음 기준 점수는 앱 녹음에 불리하다: 진짜 내 앱 녹음도 53% → 그래서 같은 마이크 녹음과 비교)
  4. 가장 높은 후보를 profiles/<이름>/voice.json 에 기록 → 다음 연결부터 그 설정으로 변환
     학습 모델이 이기면 profiles/<이름>/seedvc/ft_<시각>.pth 로 설치, 지면 버린다
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

from . import config
from . import voice_learn as VL

SEEDVC_DIR = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))
EVAL_SRC = config.ROOT / "out" / "s2st" / "gemini_live"     # 채점용 영어 문장 (Gemini Live 출력 소리)
N_EVAL = 5
REF_S = 20.0


def _base() -> tuple[str, str]:
    ck = next((SEEDVC_DIR / "checkpoints" / "models--Plachta--Seed-VC" / "snapshots").glob("*/DiT_uvit_tat_xlsr_ema.pth"))
    return str(ck), str(SEEDVC_DIR / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml")


def _train(data_dir: Path, run: str, steps: int) -> Path:
    """Seed-VC train.py 를 이 프로세스 안에서 실행 (dac 빈 껍데기 처리 포함). → 학습된 가중치 폴더"""
    from .vc_stream import _stub_dac
    cwd, path0 = os.getcwd(), list(sys.path)
    os.environ.setdefault("HF_HUB_CACHE", str(SEEDVC_DIR / "checkpoints" / "hf_cache"))
    sys.path.insert(0, str(SEEDVC_DIR))
    _stub_dac()
    os.chdir(SEEDVC_DIR)
    argv = sys.argv
    try:
        sys.argv = ["train.py", "--config", "configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml",
                    "--dataset-dir", str(data_dir), "--run-name", run, "--batch-size", "2",
                    "--max-steps", str(steps), "--save-every", str(steps), "--num-workers", "0"]
        runpy.run_path("train.py", run_name="__main__")
    finally:
        sys.argv = argv
        os.chdir(cwd)
        sys.path[:] = path0               # seed-vc 에도 app.py 가 있어서, 그대로 두면 우리 app 대신 그걸 불러옴
        if getattr(sys.modules.get("app"), "__file__", "") and str(SEEDVC_DIR) in sys.modules["app"].__file__:
            del sys.modules["app"]
    return SEEDVC_DIR / "runs" / run


def _make_ref(clips: list[Path], out: Path) -> str:
    """깨끗한(신호대잡음 높은) 모은 목소리부터 이어 붙여 REF_S 초 참조 만들기."""
    import librosa
    import soundfile as sf
    scored = []
    for c in clips:
        y, _ = librosa.load(c, sr=22050)
        scored.append((VL.quality(y, 22050)["snr_db"], y))
    scored.sort(key=lambda x: -x[0])
    ys, tot = [], 0.0
    for _, y in scored:
        ys += [y, np.zeros(int(0.15 * 22050), np.float32)]
        tot += len(y) / 22050
        if tot >= REF_S:
            break
    sf.write(out, np.concatenate(ys)[: int(REF_S * 22050)], 22050)
    return str(out)


def _score(cands: list[dict], target: np.ndarray) -> None:
    """후보마다 같은 영어 문장 N개를 실시간 방식으로 변환 → 모은 목소리 평균과의 ECAPA 코사인 평균."""
    import librosa
    import soundfile as sf
    import torch
    from .speaker_verify import emb_ecapa
    from .vc_stream import StreamVC, VCParams, load_dit
    srcs = sorted(EVAL_SRC.glob("T1_*.wav"))[:N_EVAL]
    if not srcs:
        raise FileNotFoundError(f"채점용 영어 문장이 없어요: {EVAL_SRC}")
    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25, extra_time=2.0, out_gain=0.7)
    shared = None
    for c in cands:
        models = None
        if shared is not None:
            models = (load_dit(c["ckpt"], c["cfg"], shared[0]), *shared[1:])
        vc = StreamVC(c["ckpt"], c["cfg"], c["ref"], params=p, models=models)
        if shared is None:
            shared = (vc.device, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        cos = []
        for s in srcs:
            torch.manual_seed(0)
            y, sr = sf.read(s, dtype="float32")
            vc.reset()
            out = np.concatenate([vc.push(y[i:i + sr // 10], sr) for i in range(0, len(y), sr // 10)] + [vc.flush()])
            e = emb_ecapa(librosa.resample(out, orig_sr=vc.sr, target_sr=VL.SR))
            cos.append(float(e @ target / (np.linalg.norm(e) + 1e-9)))
        c["score"] = round(float(np.mean(cos)) * 100, 1)
        print(f"[train] 후보 {c['name']}: 점수 {c['score']} (모은 목소리와의 코사인×100, 문장 {len(cos)}개)", flush=True)
        del vc
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    from . import profile as prof
    from .speaker_verify import emb_ecapa
    from app.live import _profile_ref                              # 지금 쓰는 '학습 없이 흉내' 참조 (학습 전에 불러 둠)

    d = prof.profile_dir(a.profile)
    st = VL._read(a.profile)
    used_s = st.get("seconds", 0.0)
    t0 = time.time()
    run_dir = None
    try:
        daily = sorted((d / "daily").glob("*.wav"))
        if not daily:
            raise FileNotFoundError("모은 목소리가 없어요")
        # 5개 중 1개는 채점용으로 떼어 둠: 학습·참조에 안 쓴 목소리로 채점해야 '외워서 높은 점수'를 막음.
        # 파일 이름으로 정해서 회차가 바뀌어도 같은 파일은 늘 채점용 → 지난번 모델도 채점용 목소리는 본 적 없음
        held = [c for c in daily if zlib.crc32(c.name.encode()) % 5 == 0] if len(daily) >= 10 else []
        fit = [c for c in daily if c not in held]
        tmp = Path(tempfile.mkdtemp(prefix="vctrain_"))
        for c in fit:
            shutil.copy(c, tmp / c.name)
        for c in sorted((d / "clips").glob("neutral_*.wav")):          # 등록 녹음 평온도 (크기 맞춰서)
            y, sr = librosa.load(c, sr=None)
            sf.write(tmp / f"enroll_{c.name}", VL.normalize(y, sr), sr)
        print(f"[train] '{a.profile}' 모은 목소리 {len(daily)}개 {used_s:.0f}초 → 학습·참조 {len(fit)}개 + 등록 평온 / 채점용 {len(held)}개", flush=True)

        run = f"user_{d.name}_{time.strftime('%Y%m%d%H%M%S')}"
        run_dir = _train(tmp, run, a.steps)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[train] 학습 끝 {time.time() - t0:.0f}초", flush=True)

        (d / "seedvc").mkdir(exist_ok=True)
        ref_daily = _make_ref(fit, d / "seedvc" / "ref_daily.wav")
        base_ck, base_cfg = _base()
        vj = d / "voice.json"
        cur = json.loads(vj.read_text()) if vj.exists() else None
        cands = []
        if cur and cur.get("ckpt") and Path(cur["ckpt"]).exists():
            cands.append({"name": "지금 쓰는 학습 모델", **{k: cur[k] for k in ("ckpt", "cfg", "ref")}})
        else:
            cands.append({"name": "학습 없이 흉내 (등록 녹음 참조)", "ckpt": base_ck, "cfg": base_cfg,
                          "ref": _profile_ref(a.profile)})
        cands.append({"name": "학습 없이 흉내 (모은 목소리 참조)", "ckpt": base_ck, "cfg": base_cfg, "ref": ref_daily})
        new = {"name": "새 학습 모델", "ckpt": str(run_dir / "ft_model.pth"),
               "cfg": str(run_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"), "ref": ref_daily}
        cands.append(new)

        embs = [emb_ecapa(librosa.load(c, sr=VL.SR)[0]) for c in (held or daily)]  # 같은 마이크로 모은 내 목소리 (학습에 안 쓴 것)
        target = np.mean(embs, 0)
        target /= np.linalg.norm(target)
        _score(cands, target)
        best = max(cands, key=lambda c: c["score"])

        if best is new:
            dst = d / "seedvc" / f"ft_{time.strftime('%Y%m%d%H%M%S')}.pth"
            shutil.copy(new["ckpt"], dst)
            shutil.copy(new["cfg"], d / "seedvc" / "config.yml")
            for old in (d / "seedvc").glob("ft_*.pth"):            # 예전 학습 모델은 지움
                if old != dst:
                    old.unlink()
            best = {**new, "ckpt": str(dst), "cfg": str(d / "seedvc" / "config.yml")}
        shutil.rmtree(run_dir, ignore_errors=True)
        if best.get("ckpt") == base_ck:
            best = {**best, "ckpt": None, "cfg": None}            # 기본 모델 = 학습 없이 흉내
        vj.write_text(json.dumps({"ckpt": best["ckpt"], "cfg": best["cfg"], "ref": best["ref"], "score": best["score"],
                                  "kind": best["name"], "at": time.strftime("%Y-%m-%d %H:%M:%S")},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
        with VL._lock:
            st = VL._read(a.profile)
            st.update(status="trained" if best["name"] == "새 학습 모델" else "kept", trained_s=used_s,
                      last={"scores": {c["name"]: c["score"] for c in cands}, "chosen": best["name"],
                            "seconds_used": used_s, "took_s": round(time.time() - t0)})
            VL._write(a.profile, st)
        print(f"[train] '{a.profile}' 선택: {best['name']} (점수 {best['score']}) · 총 {time.time() - t0:.0f}초", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)               # 실패한 학습 결과(약 400 MB)는 남기지 않음
        with VL._lock:
            st = VL._read(a.profile)
            st.update(status="failed", trained_s=used_s, last={"error": repr(e)[:300]})
            VL._write(a.profile, st)


if __name__ == "__main__":
    main()
