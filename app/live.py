"""실시간 번역기 (B 경로) WebSocket:  마이크 → Gemini Live Translate → 내 목소리 변환(Seed-VC) → 이어폰.

기존 번역기(/ws: 말이 끝나면 번역 → 합성)는 그대로 두고, 새 통로 /ws/live 를 더한다.

주고받는 형식
  클라이언트 → 서버:  16 kHz mono Int16 PCM (바이너리, 아무 길이나) / {"type": "stop"} (텍스트)
                     {"type": "lang", "lang": "ja"}  ← 통역 중 언어 바꾸기 (12-08). Gemini 연결만 새로 (마이크·목소리 변환 그대로)
  서버 → 클라이언트:  {"type": "ready", "sr": 22050, "block_s": 0.24}   ← 준비 끝, 이제 말해도 됨
                     내 목소리 영어 = sr 의 mono Int16 PCM (바이너리, 0.24초 조각들, 순서대로 이어서 재생)
                     {"type": "ko"|"en", "text": "..."}                  ← 말한 말 인식 · 번역 자막 (조금씩)
                     {"type": "src", "lang": "en"}                       ← Gemini 가 알아낸 말한 언어 (바뀔 때만, 12-08)
                     {"type": "lang", "lang": "ja", "ok": true, "ms": 700} ← 언어 바꾸기 끝 (실패면 ok false + message, lang 은 지금 언어)
                     {"type": "error", "message": "..."}

환경변수
  GEMINI_API_KEY          Gemini 키 (서버를 켤 때 ssh 로 넘김. 파일에 쓰지 않음)
  누구의 목소리로?  연결 주소 ?profile=<목소리 이름> (앱이 고른 목소리. 없으면 MYVOICE_LIVE_PROFILE, 기본 이현서)
    · 그 목소리 전용으로 학습한 Seed-VC 가 있으면 그것 (지금은 이현서 → MYVOICE_VC_RUN. 12-09 전 이름 이현서_ft 도 같은 목소리)
    · '쓸수록 닮아 가기'로 학습해서 더 나았던 설정이 있으면 그것 (profiles/<이름>/voice.json, pipeline.vc_train)
      voice.json 에 "tune" 이 있으면 참조 조절값(pipeline.ref_tune)으로 참조를 바꿔 씀
    · 없으면 기본 Seed-VC(학습 없이 흉내, zero-shot) + 그 사람의 평온 등록 녹음(profiles/<이름>/clips)으로 만든 참조
      (12-04 측정: 이현서 앱 녹음으로 흉내 31.1% vs 전용 학습 78.0% — 새 사용자 품질은 아직 낮음)
      + '목소리 만들기' 직후 등록 녹음으로 참조 조절해 둔 값이 있으면 그것 (profiles/<이름>/tune_enroll.pt,
        vc_train --mode enroll, 약 1~2분 뒤부터). 조절값은 참조 음성이 그대로일 때만 씀 (녹음을 다시 하면 다시 조절)
      → 앱에서 녹음하고 '목소리 만들기'를 한 사람은 누구나 바로 자기 목소리로 동시통역
  MYVOICE_VC_RUN          이현서 전용 파인튜닝 폴더 (기본 /workspace/seed-vc/runs/myvoice_1000)
  MYVOICE_VC_REF          이현서 참조 녹음을 직접 지정 (조절값 없이). 없으면 profiles/이현서/ft_voice/ref.wav + tune.pt
                          (12-09 휴대폰 평온 녹음 + 참조 조절), 그것도 없으면 data/corpus/hyunseo/wavs/C3_001.wav
  MYVOICE_VC_BLOCK/STEPS  조각 길이(초) / 변환 반복 횟수 (기본 0.24 / 15)
  MYVOICE_VC_PROMPT/CTX/GAIN  참조 음성 최대 길이(초) / 변환 앞쪽 문맥(초) / 출력 크기 배율
  MYVOICE_LIVE_PRELOAD=1  서버 시작할 때 변환 모델을 미리 GPU 에 올림 (첫 연결이 빨라짐)
  MYVOICE_LIVE_GATE       1(기본) = 말이 처음 들리기 전 무음은 Gemini 에 안 보냄, 0 = 다 보냄 (연결 주소 ?gate=0/1 이 우선)
  MYVOICE_RATE_MATCH      1(기본) = 영어 말 빠르기를 그 사람 한국어 빠르기에 맞춤 (pipeline/speech_rate.py), 0 = 끔 (?rate=0 이 우선)
  통역할 언어: 연결 주소 ?lang=en(기본, 영어) · zh(중국어, 12-08) · ja 일본어 · es 스페인어 · fr 프랑스어 · de 독일어 (12-08). 자막은 언어와 상관없이 type "en" 으로 보냄 (앱 호환)
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from collections import OrderedDict
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, WebSocket

from pipeline import config

router = APIRouter()
IDLE_S = 0.3                  # Gemini 소리가 이만큼 안 오면 말이 끝난 것으로 보고 꼬리까지 내보냄
STOP_TAIL_S = 6.0             # 정지 뒤 마지막 문장 통역을 기다리는 시간 (앱은 8초 뒤 연결을 닫음)
SILENT_HOLD_S = 1.0           # Gemini 는 영어가 없을 때도 무음을 계속 보냄 → 영어가 끝나고 이만큼 넘은 무음 조각은 안 보냄
SILENT_PEAK = 3e-3            # 조각의 최댓값이 이보다 작으면 무음
GATE_RMS = 0.015              # 말 들리기 전 거르기: 마이크 조각 RMS 가 이보다 크면 말 시작으로 봄
GATE_PREROLL_S = 0.3          # 말 시작 직전 이만큼은 같이 보냄 (첫 소리가 잘리지 않게)
_models: "OrderedDict[str, tuple]" = OrderedDict()   # 변환 모델 묶음 {가중치 파일: 묶음} (최근 쓴 순서)
MAX_MODELS = int(os.getenv("MYVOICE_VC_MAX_MODELS", "8"))  # 사람마다 다른 부분(약 114 MB)만 따로, 이 수를 넘으면 오래된 것부터 내림
FT_PROFILES = ("이현서", "이현서_ft")   # 전용 파인튜닝 Seed-VC 가 있는 목소리 (이현서_ft = 12-09 전 이름, pipeline.profile.RENAMED)
REF_MAX_S = 25.0              # 등록 녹음으로 만드는 참조 길이 상한 (VCParams.max_prompt_length 와 같게)
_load_lock = threading.Lock()
_gpu_lock = threading.Lock()  # GPU 계산은 한 번에 한 조각씩


def _seedvc_base() -> tuple[str, str]:
    """학습 없이 아무 목소리나 흉내 내는 기본 Seed-VC (xlsr-tiny) 가중치·설정."""
    sv = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))
    ck = next((sv / "checkpoints" / "models--Plachta--Seed-VC" / "snapshots").glob("*/DiT_uvit_tat_xlsr_ema.pth"))
    return str(ck), str(sv / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml")


def _profile_ref(name: str) -> str:
    """등록 녹음(평온이 있으면 평온만)의 앞뒤 무음을 잘라 이어 붙인 참조 음성 (최대 REF_MAX_S 초).
    profiles/<이름>/vc_ref.wav 로 저장해 두고, 녹음이 바뀌면 다시 만든다."""
    import librosa
    import soundfile as sf
    from pipeline import profile as prof
    d = prof.profile_dir(name)
    clips = sorted((d / "clips").glob("*.wav"),
                   key=lambda p: (config.EMOTIONS.index(p.stem.rsplit("_", 1)[0])
                                  if p.stem.rsplit("_", 1)[0] in config.EMOTIONS else 9, p.name))
    if not clips:
        raise FileNotFoundError(f"'{name}' 목소리의 등록 녹음이 없어요. 앱에서 먼저 녹음해 주세요.")
    # 녹음 품질 검사(voice_learn.enroll_problem, 녹음 받을 때와 같은 기준)를 통과한 녹음만 참조로 쓴다.
    # 검사가 생기기 전에 만든 프로필은 시끄러운 녹음이 남아 있을 수 있음: 12-05 test1 (잡음 대비 6~9 dB,
    # 음높이 약 74 Hz) → 변환하면 '영화 악당' 같은 목소리. 쓸 녹음이 없으면 변환하지 않고 다시 녹음을 부탁한다.
    from pipeline import voice_learn as VL
    bad = {}
    noisy = set()                                     # 잡음 정리 대상 (voice_learn.DENOISE_BELOW_DB 미만)
    for c in clips:
        y, sr = librosa.load(c, sr=None)
        why = VL.enroll_problem(y, sr)
        if why:
            bad[c] = why
        elif VL.quality(y, sr)["snr_db"] < VL.DENOISE_BELOW_DB:
            noisy.add(c)
    good = [c for c in clips if c not in bad]
    if not good:
        raise FileNotFoundError(f"'{name}' 목소리의 등록 녹음 상태가 나빠서 변환하면 이상하게 들려요. "
                                f"{next(iter(bad.values()))} (목소리 만들기에서 다시 녹음)")
    if bad:
        print(f"[live] '{name}' 품질 검사에서 뺀 등록 녹음: {', '.join(c.name for c in bad)}", flush=True)
    # 평온 녹음만 쓴다: 12-04 측정(학습 없는 기본 모델, 10문장) 평온만 31.1% > 감정 4개 이어 붙임 24.9%
    neutral = [c for c in good if c.stem.startswith("neutral_")]
    clips = neutral or good
    out, stamp = d / "vc_ref.wav", d / "vc_ref.json"
    # 잡음 정리 기준이 바뀌었거나, 정리가 생기기 전(12-07)에 만든 참조인데 정리할 녹음이 있으면 다시 만듦.
    #   다시 만들면 참조가 달라져 예전 맞춘 값은 안 맞으므로(ref_tune 의 ref_hash) 고를 때 다시 맞춤
    made = json.loads(stamp.read_text()).get("denoise_below") if stamp.exists() else None
    same_rule = made == VL.DENOISE_BELOW_DB or (made is None and not noisy & set(clips))
    if out.exists() and out.stat().st_mtime >= max(c.stat().st_mtime for c in clips) and same_rule:
        if made is None:
            stamp.write_text(json.dumps({"denoise_below": VL.DENOISE_BELOW_DB}))
        return str(out)
    sr, ys, total = 22050, [], 0.0
    for c in clips:
        y = VL.load_enroll(c, sr)                     # 잡음이 심한 녹음만 정리 (voice_learn.DENOISE_BELOW_DB)
        y, _ = librosa.effects.trim(y, top_db=35)
        ys += [y, np.zeros(int(0.15 * sr), np.float32)]
        total += len(y) / sr
        if total >= REF_MAX_S:
            break
    sf.write(out, np.concatenate(ys)[: int(REF_MAX_S * sr)], sr)
    stamp.write_text(json.dumps({"denoise_below": VL.DENOISE_BELOW_DB}))
    print(f"[live] '{name}' 참조 음성 만듦: 녹음 {len(ys) // 2}개 → {min(total, REF_MAX_S):.1f}초", flush=True)
    return str(out)


def _ft_voice_dir(profile: str) -> Path:
    """전용 학습 목소리(FT_PROFILES)의 참조 녹음·참조 조절값 폴더."""
    from pipeline import profile as prof
    return prof.profile_dir(profile) / "ft_voice"


def _voice(profile: str) -> tuple[str, str, str, str, str | None]:
    """목소리 이름 → (가중치, 설정, 참조 음성, 방식, 참조 조절 파일 또는 None)."""
    if profile in FT_PROFILES:
        sv = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))
        run = Path(os.getenv("MYVOICE_VC_RUN", str(sv / "runs" / "myvoice_1000")))
        ck, cfg = str(run / "ft_model.pth"), str(next(run.glob("*.yml")))
        # 12-09: 참조를 휴대폰 평온 녹음으로 + 참조 조절 → 학습에 안 쓴 진짜 내 녹음과 닮음 WavLM 86.5 → 95.0
        #   (진짜 내 녹음끼리 96.3 · 남 69.3). 감정 녹음까지 더 학습한 모델은 같은 95.0 이라 가중치는 그대로.
        #   profiles/<이름>/ft_voice/{ref.wav, tune.pt} (목소리 파일이라 git 에 안 올림). 조절값은 이 가중치로 맞춘 것.
        fv = _ft_voice_dir(profile)
        if not os.getenv("MYVOICE_VC_REF") and (fv / "ref.wav").exists():
            tune = fv / "tune.pt"
            if tune.exists():
                return ck, cfg, str(fv / "ref.wav"), "전용 학습 + 참조 조절", str(tune)
            return ck, cfg, str(fv / "ref.wav"), "전용 학습", None
        ref = os.getenv("MYVOICE_VC_REF", str(config.ROOT / "data" / "corpus" / "hyunseo" / "wavs" / "C3_001.wav"))
        return ck, cfg, ref, "전용 학습", None
    ck, cfg = _seedvc_base()
    from pipeline import profile as prof
    vj = prof.profile_dir(profile) / "voice.json"
    if vj.exists():                       # 모은 목소리로 학습·비교해서 고른 설정
        try:
            v = json.loads(vj.read_text(encoding="utf-8"))
            ref = v["ref"]
            tune = v.get("tune") if v.get("tune") and Path(v["tune"]).exists() else None
            if Path(ref).exists() and (not v.get("ckpt") or Path(v["ckpt"]).exists()):
                return v.get("ckpt") or ck, v.get("cfg") or cfg, ref, v.get("kind", "내 목소리로 학습"), tune
        except Exception as e:
            print(f"[live] '{profile}' voice.json 무시: {e!r}", flush=True)
    te = prof.profile_dir(profile) / "tune_enroll.pt"     # pipeline.vc_train TUNE_ENROLL
    if te.exists():
        return ck, cfg, _profile_ref(profile), "등록 녹음으로 참조 조절", str(te)
    return ck, cfg, _profile_ref(profile), "학습 없이 흉내", None


def voice_ready(profile: str | None, start: bool = False) -> dict:
    """이 목소리를 지금 쓸 수 있는지. 사용자 목소리는 맞추기(참조 조절)가 끝나야 씀 (pipeline.voice_learn.tune_state,
    start=True 면 안 했거나 실패·멈춘 목소리를 바로 다시 맞춤). 기본 목소리·전용 학습 목소리는 맞추지 않고 바로 씀."""
    from pipeline import profile as prof
    from pipeline import voice_learn
    if not profile or profile in FT_PROFILES or prof.is_preset(profile):
        return {"ready": True, "status": "fixed"}
    return voice_learn.tune_state(profile, start=start)


def _tuning_msg(ts: dict) -> str:
    return ts.get("message") or f"아직 목소리를 맞추는 중이에요. 약 {max(1, round(ts.get('left_s', 240) / 60))}분 뒤에 쓸 수 있어요"


def learn_target(profile: str | None, learn: str | None) -> str | None:
    """이번 연결에서 목소리를 모아 학습할 프로필 (없으면 None).
    쓸수록 닮아 가기: 앱 설정에서 동의한 사람만 (?learn=1). 전용 학습 모델이 있는 목소리(FT_PROFILES)와
    기본(시험용) 목소리는 모으지 않는다 — 기본 목소리를 고른 사람은 그 목소리 주인이 아니니까 (12-05).
    계정 주인이 다른 사람 목소리(예: 엄마)를 골라도 모은다 (12-06 사용자 요청) — 그 목소리 주인이 한 말만
    남기는 건 voice_learn.accept 의 화자 확인 + 계정 주인 비교(owner)가 맡는다. 동시통역·문장 단위 모두."""
    from pipeline import profile as prof
    if learn != "1" or not profile or profile in FT_PROFILES or prof.is_preset(profile):
        return None
    return profile


def forget(profile: str) -> None:
    """그 사람의 학습 모델을 메모리에서 내림 (모은 목소리 지우기 후)."""
    from pipeline import profile as prof
    d = str(prof.profile_dir(profile))
    with _load_lock:
        for k in [k for k in _models if k.startswith(d + "/")]:
            _models.pop(k)


def _get_models(ck: str, cfg: str):
    """가중치별 모델 묶음. 처음 보는 가중치면 사람마다 다른 부분(DiT)만 불러오고 나머지는 같이 쓴다."""
    if ck in _models:
        _models.move_to_end(ck)
        return _models[ck]
    if not _models:
        return None                       # 첫 모델: StreamVC 가 전부 불러온다
    import torch
    from pipeline.vc_stream import load_dit
    any_m = next(reversed(_models.values()))
    m = (load_dit(ck, cfg, torch.device("cuda" if torch.cuda.is_available() else "cpu")), *any_m[1:])
    _models[ck] = m
    pinned = {_seedvc_base()[0]}
    while len(_models) > MAX_MODELS:      # 오래 안 쓴 것부터 (기본 모델은 남김. 쓰고 있는 연결은 계속 씀)
        old = next((k for k in _models if k not in pinned), None)
        if old is None:
            break
        _models.pop(old)
    return m


def _vc_params():
    from pipeline.vc_stream import VCParams
    cap = os.getenv("MYVOICE_VC_ONSET_CAP", "0")
    start = os.getenv("MYVOICE_VC_START_RMS", "2e-3")      # 말 시작 문턱 (12-11 '스읍' 숨소리 없애기) · off 로 끔
    return VCParams(block_time=float(os.getenv("MYVOICE_VC_BLOCK", "0.24")),
                    diffusion_steps=int(os.getenv("MYVOICE_VC_STEPS", "15")),
                    max_prompt_length=float(os.getenv("MYVOICE_VC_PROMPT", str(REF_MAX_S))),
                    extra_time=float(os.getenv("MYVOICE_VC_CTX", "2.0")),
                    out_gain=float(os.getenv("MYVOICE_VC_GAIN", "0.7")),
                    env_cap_db=None if cap == "off" else float(cap),
                    start_rms=None if start == "off" else float(start))


def quick_tune(name: str, tries: int = 1) -> None:
    """'목소리 만들기' 직후 서버 안에서 바로 맞추기 (pipeline.voice_learn.start_enroll_tune 이 스레드로 부름).
    12-07 사용자: 교수님 라이브 데모 — 예전 길(vc_train --mode enroll 프로세스)은 녹음 뒤 약 5분 40초:
      프로그램 켜기·모델 읽기 약 80초 + 맞추기 약 42초 + 맞추기 전/후 채점(WavLM 등) 약 3분.
    여기서는 이미 올라가 있는 실시간 모델을 같이 쓰고 채점을 건너뜀 → 목표 지문 + 맞추기만 (약 1분).
    채점을 빼도 되는 이유: 처음 보는 12명(scripts/demo_check.py) 모두 맞춘 쪽이 WavLM 으로도 더 닮았음 (평균 87.2 → 93.3).
    대신 연습 문장 닮은 정도(ECAPA)가 맞춘 뒤 오히려 떨어지면 맞추기 전 그대로 둠 (kept).
    맞추는 동안 실시간 변환과 GPU 자물쇠를 한 번 고칠 때마다(약 0.35초) 나눠 씀."""
    import librosa
    from pipeline import profile as prof
    from pipeline import ref_tune
    from pipeline import voice_learn as VL
    from pipeline.speaker_verify import emb_ecapa
    from pipeline.vc_stream import StreamVC
    t0 = time.time()
    d = prof.profile_dir(name)
    out, tmp = d / "tune_enroll.pt", d / "tune_enroll.pt.new"     # pipeline.vc_train TUNE_ENROLL 과 같은 파일

    def status(**kw):
        with VL._lock:
            st = VL._read(name)
            st["enroll_tune"] = {**kw, "tries": tries, "mode": "quick", "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            VL._write(name, st)

    with VL._lock:
        started = (VL._read(name).get("enroll_tune") or {}).get("started") or t0
    status(status="tuning", started=started)
    try:
        clips = [c for c in sorted((d / "clips").glob("*.wav")) if not VL.enroll_problem(*librosa.load(c, sr=None))]
        if not clips:
            raise FileNotFoundError("품질 검사를 통과한 등록 녹음이 없어요")
        es = []                                   # 목표 = 등록 녹음 ECAPA 평균 (vc_train._centroids 와 같은 조각 나눔)
        for c in clips:
            y = VL.load_enroll(c, 16000)
            for q in ([y] if len(y) <= 15 * 16000 else [y[i:i + 160000] for i in range(0, len(y) - 48000, 160000)]):
                e = emb_ecapa(q)
                es.append(e / np.linalg.norm(e))
        target = np.mean(es, 0)
        target /= np.linalg.norm(target)
        ref = _profile_ref(name)
        ck, cfg = _seedvc_base()
        with _load_lock, _gpu_lock:
            vc = StreamVC(ck, cfg, ref, params=_vc_params(), models=_get_models(ck, cfg))
            _models[ck] = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        t1 = time.time()
        info = ref_tune.tune(vc, target, log=lambda m: print(f"[tune] '{name}' {m}", flush=True), lock=_gpu_lock)
        won = info["after"] > info["before"]
        if won:
            ref_tune.save(vc, tmp, ref, info)
            tmp.replace(out)
        else:
            out.unlink(missing_ok=True)           # 예전 녹음으로 맞춘 값도 이제 안 맞음
        del vc
        status(status="tuned" if won else "kept", info=info, prep_s=round(t1 - t0, 1), took_s=round(time.time() - t0))
        print(f"[tune] '{name}' 서버 안 맞추기 {'적용' if won else '안 닮아져서 그대로'} · 준비 {t1 - t0:.0f}초 + "
              f"맞추기 {info['took_s']:.0f}초 · 연습 문장 {info['before']} → {info['after']}", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        tmp.unlink(missing_ok=True)
        status(status="failed", error=repr(e)[:300])
    finally:
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def new_vc(profile: str | None = None):
    """연결마다 변환 상태 하나 (모델은 같은 가중치끼리 공유). → (StreamVC, 방식)"""
    from pipeline.vc_stream import StreamVC, VCParams
    profile = profile or os.getenv("MYVOICE_LIVE_PROFILE", "이현서")
    # 기본값 = 2026-12-04 실험(scripts/vc_stream_bench.py, 같은 무작위값으로 짝지어 비교)에서 고른 설정:
    #   0.24초 조각 · 반복 15 · 앞쪽 문맥 2초 → 목소리 유사도 78.0% (0.18초·반복10·문맥0.5초는 67.8%)
    #   참조 음성 전부 사용(실시간 GUI 기본 3초 → 25초 한도) · 보코더 클리핑 해제 후 0.7배
    #   말 시작 터짐 막기 0 dB (12-06 scripts/onset_check.py: 첫 낱말이 원본보다 큰 정도 영어 평균 +10.7 → +5.3 dB,
    #   닮은 정도 그대로, 사용자가 듣고 "확실히 줄었다"). MYVOICE_VC_ONSET_CAP=off 로 끔
    p = _vc_params()
    ck, cfg, ref, kind, tune = _voice(profile)
    with _load_lock, _gpu_lock:
        vc = StreamVC(ck, cfg, ref, params=p, models=_get_models(ck, cfg))
        _models[ck] = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        _models.move_to_end(ck)
        if tune:                          # 참조 조절값 (실패하면 조절 전 참조 그대로)
            from pipeline import ref_tune
            if not ref_tune.load(vc, tune, ref):
                kind = ("학습 없이 흉내" if ck == _seedvc_base()[0] else
                        "전용 학습" if profile in FT_PROFILES else "내 목소리로 학습")
    return vc, kind


def preload() -> None:
    """모델을 GPU 에 올리고 한 번 돌려 데우기 (첫 계산은 느리므로)."""
    t = time.monotonic()
    vc, _ = new_vc()                       # 이현서 (전용 학습 가중치)
    try:                                   # 기본 가중치도 미리 (새 사용자 첫 연결이 빨라지게)
        ck, cfg = _seedvc_base()
        from pipeline.vc_stream import StreamVC
        with _load_lock, _gpu_lock:
            b = StreamVC(ck, cfg, _voice(FT_PROFILES[0])[2], params=vc.p)
            _models[ck] = (b.model, b.semantic_fn, b.vocoder, b.campplus, b.to_mel, b.mel_args)
    except Exception as e:
        print(f"[live] 기본 Seed-VC 준비 실패: {e!r}", flush=True)
    with _gpu_lock:
        vc.push(np.random.default_rng(0).normal(0, 0.05, 24000).astype(np.float32), 24000)
        vc.flush()
    try:                                   # 목소리 맞추기(quick_tune)·화자 확인에 쓰는 ECAPA 도 미리 올림
        from pipeline.speaker_verify import emb_ecapa  # (처음 맞추기가 모델 읽기로 늦어지지 않게, 새 Pod 에선 수십 초)
        emb_ecapa((np.random.default_rng(0).standard_normal(16000) * 1e-2).astype(np.float32))
    except Exception as e:
        print(f"[live] ECAPA 준비 실패: {e!r}", flush=True)
    print(f"[live] 목소리 변환 준비 완료 ({time.monotonic() - t:.1f}초)", flush=True)


def _locked(fn, *args):
    with _gpu_lock:
        return fn(*args)


class TurnVoice:
    """문장 단위(/ws)도 동시통역과 같은 목소리로 (12-09 사용자: "문장 단위나 동시통역이나 Seed-VC 는 같이 가야").
    XTTS 가 만든 영어(감정 · 빠르기 · 높낮이 반영)를 동시통역과 같은 변환기(전용 학습 · 참조 조절)에 한 번 더 넣음.
    연결마다 하나. 목소리를 아직 맞추는 중이면 None → 그 문장은 XTTS 소리 그대로 (다음 문장에서 다시 확인).
    MYVOICE_TURN_VC=0 이면 예전처럼 XTTS 만."""

    def __init__(self):
        self.name = self.vc = self.kind = None

    def get(self, profile: str | None):
        if os.getenv("MYVOICE_TURN_VC", "1") == "0" or not profile:
            return None
        if profile == self.name and self.vc is not None:
            return self.vc
        self.name, self.vc, self.kind = profile, None, None
        ts = voice_ready(profile, start=True)
        if not ts["ready"]:
            print(f"[ws] '{profile}' 목소리를 아직 맞추는 중 → 이 문장은 XTTS 소리 그대로", flush=True)
            return None
        vc, kind = new_vc(profile)
        if ts["status"] == "tuned" and kind == "학습 없이 흉내":    # 맞춘 값을 못 불러옴 → 동시통역처럼 안 씀
            return None
        self.vc, self.kind = vc, kind
        print(f"[ws] 문장 단위 목소리: '{profile}' · {kind}", flush=True)
        return vc

    @staticmethod
    def start(vc) -> None:
        _locked(vc.reset)                       # 문장마다 처음부터 (앞 문장 꼬리가 섞이지 않게)

    @staticmethod
    def push(vc, x: np.ndarray, sr: int) -> np.ndarray:
        return _locked(vc.push, x, sr)

    @staticmethod
    def tail(vc) -> np.ndarray:
        return _locked(vc.flush)

    def whole(self, vc, y: np.ndarray, sr: int) -> np.ndarray:
        """문장 하나 통째로 (품질 우선 모드): 0.1초씩 넣고 꼬리까지."""
        self.start(vc)
        step = sr // 10
        return np.concatenate([self.push(vc, y[k:k + step], sr) for k in range(0, len(y), step)] + [self.tail(vc)])


def _pcm16(y: np.ndarray) -> bytes:
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


@router.get("/api/live/status")
def live_status():
    return {"vc_loaded": bool(_models), "vc_models": len(_models), "gemini_key": bool(os.environ.get("GEMINI_API_KEY"))}


LANGS = {"en": "영어", "zh": "중국어", "ja": "일본어", "es": "스페인어", "fr": "프랑스어", "de": "독일어"}


def _rate_match(name: str, q: str | None, lang: str = "en"):
    """말 빠르기 맞추기 준비. 끄기: 연결 주소 ?rate=0 또는 MYVOICE_RATE_MATCH=0. 그 사람 한국어 빠르기를 못 재면 안 함.
    영어만: 다른 언어는 아직 '보통 사람의 그 언어 빠르기' 기준을 못 재서 Gemini 빠르기 그대로 둔다."""
    if (q or os.getenv("MYVOICE_RATE_MATCH", "1")) == "0" or lang != "en":
        return None, None
    from pipeline import speech_rate as SR
    from pipeline.live_translate import OUT_SR
    try:
        ko = SR.profile_ko_rate(name)
    except Exception as e:
        print(f"[live] 말 빠르기를 못 잼 ({e!r}) → 빠르기 그대로", flush=True)
        ko = None
    if not ko:
        return None, None
    rm = SR.RateMatcher(SR.target_en_rate(ko))
    print(f"[live] 말 빠르기: '{name}' 한국어 {ko:.2f} 음절/초 (기준 {SR.KO_NORM}) → 영어 목표 {rm.target:.2f} "
          f"(기준 {SR.EN_NORM}, 배율 {SR.RATE_MIN}~{SR.RATE_MAX})", flush=True)
    return rm, SR.Stretcher(OUT_SR)


def _vc_tail(vc, st, sr: int) -> np.ndarray:
    """말이 끝났을 때: 빠르기 조절에 남은 소리까지 변환에 넣고 꼬리를 내보냄."""
    ys = []
    if st is not None:
        x = st.flush()
        if len(x):
            ys.append(vc.push(x, sr))
    ys.append(vc.flush())
    return np.concatenate(ys)


@router.websocket("/ws/live")
async def ws_live(sock: WebSocket):
    await sock.accept()
    from pipeline.live_translate import OUT_SR, LiveTranslator

    async def say(**m):
        await sock.send_text(json.dumps(m, ensure_ascii=False))

    profile = sock.query_params.get("profile") or None
    lang = sock.query_params.get("lang") or "en"        # 목소리 모델을 올리기 전에 먼저 확인
    if lang not in LANGS:
        await say(type="error", code="lang", message=f"아직 지원하지 않는 언어예요: {lang} (" + " · ".join(f"{v} {k}" for k, v in LANGS.items()) + ")")
        await sock.close()
        return
    # 목소리를 다 맞추기 전에는 안 씀 (12-06 사용자: "무조건 맞추고 나서"). 안 했거나 실패·멈췄으면 여기서 다시 맞추기 시작
    ts = voice_ready(profile, start=True)
    if not ts["ready"]:
        await say(type="error", code="tuning", status=ts["status"], left_s=ts.get("left_s"), message=_tuning_msg(ts))
        await sock.close()
        return
    try:
        vc, kind = await asyncio.to_thread(new_vc, profile)
    except FileNotFoundError as e:
        await say(type="error", message=str(e))
        await sock.close()
        return
    except Exception as e:
        await say(type="error", message=f"목소리 변환 준비 실패: {e!r}")
        await sock.close()
        return
    if ts["status"] == "tuned" and kind == "학습 없이 흉내":   # 맞춘 값을 못 불러옴 (그 뒤 녹음이 바뀜 등)
        from pipeline import voice_learn                     # → 맞추기 전 목소리로 몰래 쓰지 않고 다시 맞춤
        print(f"[live] '{profile}' 맞춘 값을 못 써서 다시 맞춤", flush=True)
        voice_learn.start_enroll_tune(profile)
        ts = voice_ready(profile)
        await say(type="error", code="tuning", status=ts["status"], left_s=ts.get("left_s"), message=_tuning_msg(ts))
        await sock.close()
        return

    audio_q: asyncio.Queue = asyncio.Queue()
    # 말이 처음 들리기 전의 무음은 Gemini 에 안 보냄 (앞 무음이 있으면 통역 시작이 늦고 들쭉날쭉해짐, 12-04 실측)
    #   12-04 실측 (앞 무음 1초, 10문장×3회): 거르기 끔 성공 16/30 · 중앙 −78 ms → 켬 27/30 · 중앙 −653 ms
    gate = sock.query_params.get("gate", os.getenv("MYVOICE_LIVE_GATE", "1")) == "1"
    learn_name = learn_target(profile, sock.query_params.get("learn"))
    owner = sock.query_params.get("owner") or None   # 계정 주인 목소리: 다른 사람 목소리를 골라 쓰면 주인이 한 말은 안 모음
    col = None
    if learn_name:
        from pipeline import voice_learn
        col = voice_learn.Collector(learn_name)
    t = {"mic0": None, "gem0": None, "out0": None}
    who = profile or os.getenv("MYVOICE_LIVE_PROFILE", "이현서")
    rm, st = await asyncio.to_thread(_rate_match, who, sock.query_params.get("rate"), lang)
    # 지금 쓰는 Gemini 세션 · 언어 · 말 빠르기. 통역 중에 언어를 바꾸면 이것만 바꿔 끼움 (12-08)
    g = {"lt": None, "lang": lang, "rm": rm, "st": st}

    try:
        g["lt"] = await LiveTranslator(target=lang).__aenter__()
        await say(type="ready", sr=vc.sr, block_s=round(vc.block / vc.sr, 3),
                  voice=who, vc=kind, lang=lang, rate=round(rm.target, 2) if rm else None)

        async def switch(new):                # 통역 중 언어 바꾸기: 새 세션을 먼저 열고 바꿔 끼운 뒤 옛 세션을 닫음
            if new not in LANGS:
                await say(type="lang", lang=g["lang"], ok=False, message=f"아직 지원하지 않는 언어예요: {new}")
                return
            if new == g["lang"]:
                await say(type="lang", lang=new, ok=True, ms=0)
                return
            t0, nt = time.monotonic(), None
            try:                                  # 그동안 들어온 마이크 소리는 소켓에 쌓였다가 새 세션으로 감
                nt = await LiveTranslator(target=new).__aenter__()
                rm2, st2 = await asyncio.to_thread(_rate_match, who, sock.query_params.get("rate"), new)
            except Exception as e:
                if nt is not None:                # 새 세션은 열렸는데 그 뒤가 실패 → 닫고 지금 언어로 계속
                    try:
                        await nt.__aexit__(None, None, None)
                    except Exception:
                        pass
                print(f"[live] 언어 바꾸기 실패 {g['lang']} → {new}: {e!r}", flush=True)
                await say(type="lang", lang=g["lang"], ok=False, message=f"{LANGS[new]}로 바꾸지 못했어요: {e!r}"[:200])
                return
            old = g["lt"]
            g.update(lt=nt, lang=new, rm=rm2, st=st2)
            try:                                  # 옛 세션이 이미 보낸 소리·자막은 끝까지 전달됨
                await asyncio.wait_for(old.__aexit__(None, None, None), 3)
            except Exception as e:                # 닫기가 늦거나 실패해도 새 세션으로 넘어가게 끝 표시
                print(f"[live] 옛 Gemini 세션 닫기 실패 (무시): {e!r}", flush=True)
                old._q.put_nowait(("closed", None))
            ms = round((time.monotonic() - t0) * 1000)
            print(f"[live] 언어 바꿈 → {new} ({ms} ms)", flush=True)
            await say(type="lang", lang=new, ok=True, ms=ms)

        async def mic():                      # 휴대폰 마이크 → Gemini
            opened, pre = not gate, b""
            while True:
                msg = await sock.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    if t["mic0"] is None:
                        t["mic0"] = time.monotonic()
                    b = msg["bytes"]
                    if col is not None:            # 깨끗한 내 목소리 덩어리가 끝날 때마다 저장 (스레드)
                        for y in col.feed(b, time.monotonic()):
                            asyncio.get_running_loop().run_in_executor(None, voice_learn.accept, learn_name, y, owner)
                    if not opened:
                        x = np.frombuffer(b, "<i2").astype(np.float32) / 32768
                        if not len(x) or np.sqrt(np.mean(x ** 2)) < GATE_RMS:
                            pre = (pre + b)[-int(GATE_PREROLL_S * 16000) * 2:]
                            continue
                        opened, b, pre = True, pre + b, b""
                        print(f"[live] 말 시작 감지 {(time.monotonic() - t['mic0']) * 1000:.0f} ms → Gemini 로 보내기 시작", flush=True)
                    await g["lt"].send(b)
                elif not msg.get("text"):
                    continue
                elif (m := json.loads(msg["text"])).get("type") == "lang":
                    await switch(m.get("lang"))
                elif m.get("type") == "stop":
                    # 정지 버튼: 마이크는 끝났지만 Gemini 가 마지막 문장을 마저 통역하도록 무음을 잠깐 더 보낸다
                    # (Gemini 는 끝 신호 대신 이어지는 무음을 듣고 문장이 끝난 걸 안다)
                    silence = bytes(2 * 1600)            # 100 ms (16 kHz Int16)
                    for _ in range(int(STOP_TAIL_S * 10)):
                        await g["lt"].send(silence)
                        await asyncio.sleep(0.1)
                    return

        async def gemini():                   # Gemini → (영어 소리는 변환 대기줄로, 자막은 바로 휴대폰으로)
            while True:
                lt = g["lt"]
                async for kind, val in lt.events():
                    if kind == "audio":
                        if t["gem0"] is None:
                            t["gem0"] = time.monotonic()
                        audio_q.put_nowait(val)
                    elif kind in ("ko", "en"):
                        if kind == "en" and g["rm"] is not None and lt is g["lt"]:
                            g["rm"].add_text(val)
                        await say(type=kind, text=val)
                    elif kind == "src":           # 말한 언어 (Gemini 가 알아냄, 한국어가 아니어도 통역됨)
                        await say(type="src", lang=val)
                    elif kind == "error":
                        if lt is not g["lt"]:     # 바꾸느라 닫은 옛 세션 → 새 세션으로 넘어감
                            break
                        await say(type="error", message="Gemini 연결이 끊겼어요: " + str(val)[:200])
                        return
                if lt is g["lt"]:                 # 언어를 바꾼 게 아니라 그냥 끝남
                    return

        async def voice():                    # 영어 소리 → 내 목소리 → 휴대폰
            dirty = False                     # 꼬리를 아직 안 내보낸 소리가 있는지
            loud_at = None                    # 마지막으로 소리가 있던 조각을 보낸 시각
            while True:
                try:
                    b = await asyncio.wait_for(audio_q.get(), timeout=IDLE_S)
                except asyncio.TimeoutError:
                    if not dirty:
                        continue
                    y = await asyncio.to_thread(_locked, _vc_tail, vc, g["st"], OUT_SR)
                    dirty = False
                else:
                    while not audio_q.empty():          # 밀린 조각은 한꺼번에
                        b += audio_q.get_nowait()
                    x = np.frombuffer(b, "<i2").astype(np.float32) / 32768
                    rm, st = g["rm"], g["st"]
                    if rm is not None:                 # 말 빠르기: 그 사람이 한국어 말하는 빠르기로 (speech_rate)
                        rm.add_audio(x, OUT_SR)
                        x = st.push(x, rm.factor())
                    y = await asyncio.to_thread(_locked, vc.push, x, OUT_SR) if len(x) else np.zeros(0, np.float32)
                    dirty = True
                if len(y):
                    now = time.monotonic()
                    if np.abs(y).max() > SILENT_PEAK:
                        loud_at = now
                    elif loud_at is None or now - loud_at > SILENT_HOLD_S:
                        continue                  # 영어가 끝난 뒤 이어지는 무음은 휴대폰에 안 보냄 (데이터 절약)
                    if t["out0"] is None and np.abs(y).max() > 1e-3:
                        t["out0"] = time.monotonic()
                        m0 = t["mic0"] or t["out0"]
                        print(f"[live] 마이크 시작 → Gemini 첫 소리 {((t['gem0'] or m0) - m0) * 1000:.0f} ms"
                              f" → 내 목소리 첫 소리 {(t['out0'] - m0) * 1000:.0f} ms", flush=True)
                    if col is not None:                # 에코 판단용: 보낸 영어 소리 (휴대폰 재생 시각 추정)
                        col.add_output(y, vc.sr, now)
                    await sock.send_bytes(_pcm16(y))

        tasks = [asyncio.create_task(c()) for c in (mic, gemini, voice)]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
        for d in done:
            if d.exception():
                raise d.exception()
    except Exception as e:
        try:
            await say(type="error", message=f"실시간 번역 오류: {e!r}"[:300])
        except Exception:
            pass
    finally:
        if g["lt"] is not None:                   # 지금 Gemini 세션 닫기 (언어를 바꿨으면 마지막 세션)
            try:
                await g["lt"].__aexit__(None, None, None)
            except Exception as e:
                print(f"[live] Gemini 세션 닫기 실패 (무시): {e!r}", flush=True)
        if col is not None:                       # 들고 있던 말 덩어리 정리 + 에코 판단 기록
            try:
                for y in col.finish():
                    asyncio.get_running_loop().run_in_executor(None, voice_learn.accept, learn_name, y, owner)
                print(f"[learn] '{learn_name}' 연결 끝 · 스피커 소리 섞임 판단 {col.echo_info()}", flush=True)
            except Exception as e:
                print(f"[learn] 연결 끝 정리 실패: {e!r}", flush=True)
        ms = [m for m in vc.proc_ms if m > 5]
        if ms:
            print(f"[live] 연결 끝 · 변환 조각 {len(ms)}개 평균 {np.mean(ms):.0f} ms · 최대 {np.max(ms):.0f} ms", flush=True)
        try:
            await sock.close()
        except Exception:
            pass
