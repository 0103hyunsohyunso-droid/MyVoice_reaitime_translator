"""모은 내 목소리로 Seed-VC 학습·참조 조절 → '더 나을 때만' 교체 (서버가 백그라운드로 실행: pipeline.voice_learn).

  python -m pipeline.vc_train --profile <이름> [--steps 500]        # 쓸수록 닮아 가기 (모은 목소리)
  python -m pipeline.vc_train --profile <이름> --mode enroll         # 목소리 만들기 직후 (등록 녹음만으로 참조 조절)

모은 목소리 (--mode daily, 기본)
  1. 학습 데이터 = profiles/<이름>/daily/*.wav (동시통역 중 모은 깨끗한 내 목소리, 크기 맞춤)
                 + 등록 녹음 중 평온(크기 맞춤)
  2. 기본 Seed-VC 에서 500단계 학습 (4090 에서 약 1분. 실험: 깨끗한 한국어 1분 → 42.0% → 65.4%)
     환경변수 MYVOICE_TRAIN_FT=0 이면 이 학습은 건너뜀 (참조 조절만)
  3. 공정한 비교: '그 사람이 앱으로 녹음한 목소리'(모은 목소리) 평균에 얼마나 가까운지를 두 잣대로 채점
     ECAPA = 참조 조절이 높이도록 맞추는 잣대 / WavLM = 아무 후보도 맞추지 않은 잣대 (12-05)
     고르기(_pick): WavLM 이 가장 높은 후보, 단 WavLM 차이가 WAVLM_TIE 안이면 ECAPA 가 높은 쪽.
       왜: 참조 조절은 ECAPA 를 직접 높이므로 ECAPA 만으로 고르면 늘 유리하다 (점수 부풀리기 위험).
       12-05 시험용 목소리: ECAPA 57.6 → 78.9 인데 WavLM 92.8 → 92.9 (그대로).
       12-05 여러 사람 시험대(scripts/ref_tune_exp.py --spk panel, 한국어 10명)에선 두 잣대가 같은 방향:
       참조 조절이 흉내보다 ECAPA +26 · WavLM +8 (10명 모두)
     모은 목소리 5개 중 1개는 학습·참조·조절에 쓰지 않고 채점에만 씀 (10개 미만이면 전부로 채점)
     - 같은 영어 문장 N개(Gemini 영어 소리)를 후보마다 실시간 방식 그대로 변환, 같은 무작위값
     - 후보: 지금 쓰는 설정 · 기본 모델+모은 목소리 참조 · 그 참조를 조절한 것(pipeline.ref_tune, 약 45초)
             · 새 학습 모델+모은 목소리 참조
     (코퍼스 녹음 기준 점수는 앱 녹음에 불리하다: 진짜 내 앱 녹음도 53% → 그래서 같은 마이크 녹음과 비교)
  4. 가장 높은 후보를 profiles/<이름>/voice.json 에 기록 → 다음 연결부터 그 설정으로 변환
     학습 모델이 이기면 profiles/<이름>/seedvc/ft_<시각>.pth, 참조 조절이 이기면 seedvc/tune_<시각>.pt 로 남기고
     진 후보 파일은 지운다

등록 녹음 (--mode enroll): '목소리 만들기'를 누르면 서버가 실행 (모은 목소리가 아직 없는 새 사용자용)
  참조 = 평온 등록 녹음(app.live._profile_ref), 목표 = 등록 녹음 전부의 ECAPA 평균
  학습 없이 흉내 vs 참조 조절을 같은 방식으로 채점 → 조절이 나으면 profiles/<이름>/tune_enroll.pt
  (등록 녹음이 몇 개뿐이라 채점용으로 떼어 둘 녹음이 없음: 목표 = 채점 기준. 대신 채점 문장은 연습 문장과 다름)
  voice.json 이 없을 때 앱이 이 파일을 쓴다. 상태는 learn.json 의 "enroll_tune".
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
TUNE_ENROLL = "tune_enroll.pt"                              # 등록 녹음으로 조절한 값 (profiles/<이름>/)
WAVLM_TIE = 0.5      # 이 차이(코사인×100) 안의 WavLM 은 같은 점수로 보고 ECAPA 로 가름 (시험대에서 문장 5개 흔들림 수준)


def _pick(cands: list[dict]) -> dict:
    """채점한 후보 중 고르기: 아무도 맞추지 않은 잣대(WavLM)가 먼저, 비슷하면(WAVLM_TIE 안) ECAPA."""
    if any(c.get("score_wavlm") is None for c in cands):          # WavLM 을 못 잰 경우 (옛 방식)
        return max(cands, key=lambda c: c["score"])
    top = max(c["score_wavlm"] for c in cands)
    near = [c for c in cands if c["score_wavlm"] >= top - WAVLM_TIE]
    return max(near, key=lambda c: (c["score"], c["score_wavlm"]))


def _base() -> tuple[str, str]:
    ck = next((SEEDVC_DIR / "checkpoints" / "models--Plachta--Seed-VC" / "snapshots").glob("*/DiT_uvit_tat_xlsr_ema.pth"))
    return str(ck), str(SEEDVC_DIR / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml")


def _train(data_dir: Path, run: str, steps: int, init: str | None = None) -> Path:
    """Seed-VC train.py 를 이 프로세스 안에서 실행 (dac 빈 껍데기 처리 포함). → 학습된 가중치 폴더
    init: 시작 가중치 (없으면 기본 Seed-VC, 예: 나이 든 목소리로 이어 학습한 기본 모델)"""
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
        if init:
            sys.argv += ["--pretrained-ckpt", init]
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


def _score(cands: list[dict], targets: dict) -> None:
    """후보마다 같은 영어 문장 N개를 실시간 방식으로 변환 → 목표 목소리 평균과의 코사인 평균 (×100).
    targets = _centroids(...) = {"ecapa": 평균, "wavlm": 평균}. c["score"] = ECAPA, c["score_wavlm"] = WavLM."""
    import librosa
    import soundfile as sf
    import torch
    from .speaker_verify import emb_ecapa, emb_wavlm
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
        if c.get("tune_target") is not None:      # 이 후보는 여기서 참조 조절 (목표 = 학습용 목소리 평균)
            from . import ref_tune
            c["tune_info"] = ref_tune.tune(vc, c["tune_target"])
            ref_tune.save(vc, c["tune"], c["ref"], c["tune_info"])
            torch.cuda.empty_cache()
        elif c.get("tune"):                       # 전에 조절해 둔 값
            from . import ref_tune
            if not ref_tune.load(vc, c["tune"], c["ref"]):
                c["tune"] = None
        cos, cosw = [], []
        for s in srcs:
            torch.manual_seed(0)
            y, sr = sf.read(s, dtype="float32")
            vc.reset()
            out = np.concatenate([vc.push(y[i:i + sr // 10], sr) for i in range(0, len(y), sr // 10)] + [vc.flush()])
            o16 = librosa.resample(out, orig_sr=vc.sr, target_sr=VL.SR)
            e = emb_ecapa(o16)
            cos.append(float(e @ targets["ecapa"] / (np.linalg.norm(e) + 1e-9)))
            w = emb_wavlm(o16)
            cosw.append(float(w @ targets["wavlm"] / (np.linalg.norm(w) + 1e-9)))
        c["score"] = round(float(np.mean(cos)) * 100, 1)
        c["score_wavlm"] = round(float(np.mean(cosw)) * 100, 1)
        print(f"[train] 후보 {c['name']}: 점수 ECAPA {c['score']} · WavLM {c['score_wavlm']} "
              f"(목표 목소리와의 코사인×100, 문장 {len(cos)}개)", flush=True)
        del vc
        torch.cuda.empty_cache()


def _centroid(clips: list[Path]) -> np.ndarray:
    import librosa
    from .speaker_verify import emb_ecapa
    e = np.mean([emb_ecapa(librosa.load(c, sr=VL.SR)[0]) for c in clips], 0)
    return e / np.linalg.norm(e)


def _centroids(clips: list[Path]) -> dict:
    """채점 목표: 녹음들의 ECAPA·WavLM 평균 (길이 1). 15초 넘는 녹음은 10초 조각마다 (WavLM 메모리)."""
    import librosa
    from .speaker_verify import emb_ecapa, emb_wavlm
    es, ws = [], []
    for c in clips:
        y = VL.load_enroll(c, VL.SR)                 # 잡음이 심한 녹음만 정리 (서버 안 맞추기와 같게)
        for q in ([y] if len(y) <= 15 * VL.SR else [y[i:i + 10 * VL.SR] for i in range(0, len(y) - 3 * VL.SR, 10 * VL.SR)]):
            e, w = emb_ecapa(q), emb_wavlm(q)
            es.append(e / np.linalg.norm(e))
            ws.append(w / np.linalg.norm(w))
    out = {"ecapa": np.mean(es, 0), "wavlm": np.mean(ws, 0)}
    return {k: v / np.linalg.norm(v) for k, v in out.items()}


def _set_status(name: str, **kw) -> None:
    with VL._lock:
        st = VL._read(name)
        st.update(kw)
        VL._write(name, st)


def enroll(name: str) -> None:
    """등록 녹음만으로 참조 조절 → 학습 없이 흉내보다 나으면 tune_enroll.pt (아니면 지움)."""
    from . import profile as prof
    from app.live import _profile_ref
    d = prof.profile_dir(name)
    out, tmp = d / TUNE_ENROLL, d / (TUNE_ENROLL + ".new")
    t0 = time.time()
    with VL._lock:                                          # 앱에 보이는 '맞추는 중' 시작 시각은 서버가 적은 그대로
        prev = VL._read(name).get("enroll_tune") or {}
    started = prev.get("started") if prev.get("status") == "queued" else None
    tries = prev.get("tries") or 1                          # 몇 번째 시도인지 (voice_learn.tune_state 가 다시 맞출 때 씀)
    _set_status(name, enroll_tune={"status": "tuning", "started": started or t0, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "tries": tries})
    try:
        import librosa
        clips = sorted((d / "clips").glob("*.wav"))
        # 목표(닮을 목소리)도 참조와 같은 품질 검사를 통과한 녹음만: 검사 전에 만든 프로필엔 시끄러운 옛 녹음이
        # 남아 있을 수 있음 (12-05 test1: 잡음 대비 6~9 dB 녹음 4개가 목표에 섞여 조절이 그쪽으로 끌려감)
        clips = [c for c in clips if not VL.enroll_problem(*librosa.load(c, sr=None))]
        if not clips:
            raise FileNotFoundError("품질 검사를 통과한 등록 녹음이 없어요")
        ref = _profile_ref(name)
        targets = _centroids(clips)
        base_ck, base_cfg = _base()
        cands = [{"name": "학습 없이 흉내", "ckpt": base_ck, "cfg": base_cfg, "ref": ref},
                 {"name": "참조 조절", "ckpt": base_ck, "cfg": base_cfg, "ref": ref, "tune": str(tmp),
                  "tune_target": targets["ecapa"]}]
        print(f"[tune] '{name}' 등록 녹음 {len(clips)}개로 참조 조절 시작", flush=True)
        _score(cands, targets)
        won = _pick(cands) is cands[1]
        if won:
            tmp.replace(out)
        else:
            tmp.unlink(missing_ok=True)
            out.unlink(missing_ok=True)                     # 예전 녹음으로 조절한 값도 이제 안 맞음
        _set_status(name, enroll_tune={"status": "tuned" if won else "kept",
                                       "scores": {c["name"]: c["score"] for c in cands},
                                       "scores_wavlm": {c["name"]: c.get("score_wavlm") for c in cands},
                                       "info": cands[1].get("tune_info"), "took_s": round(time.time() - t0),
                                       "at": time.strftime("%Y-%m-%d %H:%M:%S"), "tries": tries})
        print(f"[tune] '{name}' {'참조 조절 적용' if won else '조절이 더 낫지 않아서 그대로'} "
              f"(ECAPA {cands[0]['score']} → {cands[1]['score']} · WavLM {cands[0].get('score_wavlm')} → "
              f"{cands[1].get('score_wavlm')}) · 총 {time.time() - t0:.0f}초", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        tmp.unlink(missing_ok=True)
        _set_status(name, enroll_tune={"status": "failed", "error": repr(e)[:300], "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                       "tries": tries})


def daily(name: str, steps: int, do_ft: bool) -> None:
    import librosa
    import soundfile as sf
    from . import profile as prof
    from app.live import _profile_ref                              # 지금 쓰는 '학습 없이 흉내' 참조 (학습 전에 불러 둠)

    d = prof.profile_dir(name)
    st = VL._read(name)
    used_s = st.get("seconds", 0.0)
    t0 = time.time()
    stamp = time.strftime("%Y%m%d%H%M%S")
    run_dir = None
    sd = d / "seedvc"
    tune_new = sd / f"tune_{stamp}.pt"
    try:
        daily_clips = sorted((d / "daily").glob("*.wav"))
        if not daily_clips:
            raise FileNotFoundError("모은 목소리가 없어요")
        # 5개 중 1개는 채점용으로 떼어 둠: 학습·참조·조절에 안 쓴 목소리로 채점해야 '외워서 높은 점수'를 막음.
        # 파일 이름으로 정해서 회차가 바뀌어도 같은 파일은 늘 채점용 → 지난번 모델도 채점용 목소리는 본 적 없음
        held = [c for c in daily_clips if zlib.crc32(c.name.encode()) % 5 == 0] if len(daily_clips) >= 10 else []
        fit = [c for c in daily_clips if c not in held]
        print(f"[train] '{name}' 모은 목소리 {len(daily_clips)}개 {used_s:.0f}초 → 학습·참조·조절 {len(fit)}개 + 등록 평온 / 채점용 {len(held)}개", flush=True)
        if do_ft:
            tmp = Path(tempfile.mkdtemp(prefix="vctrain_"))
            for c in fit:
                shutil.copy(c, tmp / c.name)
            for c in sorted((d / "clips").glob("neutral_*.wav")):          # 등록 녹음 평온도 (크기 맞춰서)
                y, sr = librosa.load(c, sr=None)
                sf.write(tmp / f"enroll_{c.name}", VL.normalize(y, sr), sr)
            run_dir = _train(tmp, f"user_{d.name}_{stamp}", steps)
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"[train] 학습 끝 {time.time() - t0:.0f}초", flush=True)

        sd.mkdir(exist_ok=True)
        ref_daily = _make_ref(fit, sd / f"ref_daily_{stamp}.wav")   # 회차마다 새 파일 → '지금 쓰는 설정'의 참조는 그대로
        base_ck, base_cfg = _base()
        vj = d / "voice.json"
        cur = json.loads(vj.read_text()) if vj.exists() else None
        if cur and Path(cur["ref"]).exists() and (not cur.get("ckpt") or Path(cur["ckpt"]).exists()):
            first = {"name": "지금 쓰는 설정", "ckpt": cur.get("ckpt") or base_ck, "cfg": cur.get("cfg") or base_cfg,
                     "ref": cur["ref"], "tune": cur.get("tune") if cur.get("tune") and Path(cur["tune"]).exists() else None}
        else:                                                          # 앱이 지금 쓰는 것과 같음 (app.live._voice)
            te = d / TUNE_ENROLL
            try:
                first = {"name": "등록 녹음 참조" + (" (조절)" if te.exists() else ""), "ckpt": base_ck, "cfg": base_cfg,
                         "ref": _profile_ref(name), "tune": str(te) if te.exists() else None}
            except FileNotFoundError as e:                             # 등록 녹음이 품질 검사를 못 넘음 → 모은 목소리 후보끼리만
                print(f"[train] 등록 녹음 후보는 뺌: {e}", flush=True)
                first = None
        cands = [*([first] if first else []),
                 {"name": "학습 없이 흉내 (모은 목소리 참조)", "ckpt": base_ck, "cfg": base_cfg, "ref": ref_daily},
                 {"name": "참조 조절 (모은 목소리)", "ckpt": base_ck, "cfg": base_cfg, "ref": ref_daily,
                  "tune": str(tune_new), "tune_target": _centroid(fit)}]
        new = None
        if run_dir is not None:
            new = {"name": "새 학습 모델", "ckpt": str(run_dir / "ft_model.pth"),
                   "cfg": str(run_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"), "ref": ref_daily}
            cands.append(new)

        targets = _centroids(held or daily_clips)    # 같은 마이크로 모은 내 목소리 (학습에 안 쓴 것)
        _score(cands, targets)
        best = _pick(cands)

        if best is new:
            dst = sd / f"ft_{stamp}.pth"
            shutil.copy(new["ckpt"], dst)
            shutil.copy(new["cfg"], sd / "config.yml")
            for old in sd.glob("ft_*.pth"):                        # 예전 학습 모델은 지움
                if old != dst:
                    old.unlink()
            best = {**new, "ckpt": str(dst), "cfg": str(sd / "config.yml")}
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)
        if best.get("ckpt") == base_ck:
            best = {**best, "ckpt": None, "cfg": None}            # 기본 모델 = 학습 없이 흉내
        vj.write_text(json.dumps({"ckpt": best["ckpt"], "cfg": best["cfg"], "ref": best["ref"], "tune": best.get("tune"),
                                  "score": best["score"], "score_wavlm": best.get("score_wavlm"),
                                  "kind": best["name"], "source": "daily",
                                  "at": time.strftime("%Y-%m-%d %H:%M:%S")},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
        keep = {str(best["ref"]), str(best.get("tune"))}
        for f in [*sd.glob("ref_daily*.wav"), *sd.glob("tune_*.pt")]:  # 진 후보의 참조·조절값은 지움
            if str(f) not in keep:
                f.unlink()
        _set_status(name, status="kept" if first and best["name"] == first["name"] else "trained", trained_s=used_s,
                    last={"scores": {c["name"]: c["score"] for c in cands},
                          "scores_wavlm": {c["name"]: c.get("score_wavlm") for c in cands}, "chosen": best["name"],
                          "seconds_used": used_s, "took_s": round(time.time() - t0)})
        print(f"[train] '{name}' 선택: {best['name']} (ECAPA {best['score']} · WavLM {best.get('score_wavlm')}) "
              f"· 총 {time.time() - t0:.0f}초", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)               # 실패한 학습 결과(약 400 MB)는 남기지 않음
        tune_new.unlink(missing_ok=True)
        _set_status(name, status="failed", trained_s=used_s, last={"error": repr(e)[:300]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--mode", choices=["daily", "enroll"], default="daily")
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    if a.mode == "enroll":
        enroll(a.profile)
    else:
        daily(a.profile, a.steps, os.getenv("MYVOICE_TRAIN_FT", "1") != "0")


if __name__ == "__main__":
    main()
