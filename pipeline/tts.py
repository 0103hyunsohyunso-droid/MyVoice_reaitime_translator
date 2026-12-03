"""화자 프로필 기반 교차 언어 TTS (XTTS-v2) + 운율 전이.

XTTS-v2는 참조 음성에서 두 가지 벡터를 뽑아 GPT 디코더에 조건(conditioning)으로 주입한다.
  - gpt_cond_latent  [1, 32, 1024] : 말투·억양·감정 스타일
  - speaker_embedding [1, 512, 1]  : 음색(누구의 목소리인지)
등록 단계에서 이 벡터를 미리 .npy로 저장해 두므로, 실시간 단계에서는 추출 연산이 필요 없다.

감정 반영 3단계:
  1) 감정별 gpt_cond_latent 를 감정 확률로 가중 혼합해 주입
  2) 원 발화의 말 속도 변화 → XTTS speed 파라미터
  3) 원 발화의 피치·음량 변화 → 합성 후 피치 이동/게인 (폐루프: 출력 피치를 재측정해 목표에 맞춤)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import config
from . import prosody as P

XTTS_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
_model = None


def model_files() -> dict[str, str]:
    """기본 XTTS-v2 파일 경로 (없으면 다운로드).
    주의: download_model()[0] 은 폴더가 아니라 model.pth 경로를 돌려줌.
    dvae.pth·mel_stats.pth 는 학습에만 필요하고 기본 다운로드에 없을 수 있어 HF coqui/XTTS-v2 에서 받는다."""
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    from TTS.utils.manage import ModelManager
    p = Path(ModelManager().download_model(XTTS_NAME)[0])
    d = p.parent if p.is_file() else p
    out = {"dir": d, "ckpt": d / "model.pth", "vocab": d / "vocab.json"}
    for key, f in (("dvae", "dvae.pth"), ("mel", "mel_stats.pth")):
        q = d / f
        if not q.exists():
            from huggingface_hub import hf_hub_download
            q = Path(hf_hub_download("coqui/XTTS-v2", f))
        out[key] = q
    return {k: str(v) for k, v in out.items()}


def load():
    global _model
    if _model is None:
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        import torch
        from TTS.api import TTS
        tts = TTS(XTTS_NAME).to(config.device())
        _model = tts.synthesizer.tts_model
        if config.XTTS_FT:  # 화자 맞춤 파인튜닝한 GPT 가중치 덮어쓰기
            apply_finetune(_model, config.XTTS_FT)
        _model.eval()
        torch.set_grad_enabled(False)
    return _model


_base = {}


def apply_finetune(m, path: str | None):
    """화자 맞춤 가중치(finetune_xtts.py / finetune_decoder.py 출력)를 모델에 적용.
    파일에 'gpt' 만 있으면 GPT만, 'decoder' 도 있으면 HiFi-GAN 디코더까지 바꾼다. path=None 이면 기본 모델로 복원."""
    import torch
    parts = {"gpt": m.gpt, "decoder": m.hifigan_decoder.waveform_decoder}
    if not _base:
        for k, mod in parts.items():
            _base[k] = {n: v.detach().clone().cpu() for n, v in mod.state_dict().items()}
    ck = torch.load(path, map_location="cpu", weights_only=False) if path else {}
    for k, mod in parts.items():
        if k in ck:
            sd = ck[k]
            if k == "gpt":
                sd = {n[len("gpt."):]: v for n, v in sd.items() if n.startswith("gpt.")}
        else:
            sd = _base[k]
        missing, unexpected = mod.load_state_dict(sd, strict=False)
        if k in ck:
            print(f"[tts] 파인튜닝 {k} 적용: {os.path.basename(path)} (빠진 키 {len(missing)}, 남는 키 {len(unexpected)})")
    # 추론용 래퍼(gpt_inference)는 같은 모듈을 참조하므로 따로 갱신할 필요 없음


def conditioning_from_files(paths: list[str]):
    """참조 음성 파일들 → (gpt_cond_latent, speaker_embedding) numpy."""
    m = load()
    gpt, spk = m.get_conditioning_latents(audio_path=paths, gpt_cond_len=30,
                                          max_ref_length=60, sound_norm_refs=False)
    return gpt.cpu().numpy(), spk.cpu().numpy()


def mix_latents(latents: dict[str, np.ndarray], scores: dict[str, float], sharpen: float = 2.0):
    """감정 확률로 감정별 latent를 가중 평균. 등록 안 된 감정은 neutral로 대체."""
    avail = {e: latents[e] for e in latents}
    w = {}
    for e, s in scores.items():
        tgt = e if e in avail else "neutral"
        if tgt in avail:
            w[tgt] = w.get(tgt, 0.0) + s ** sharpen
    tot = sum(w.values()) or 1.0
    return sum((v / tot) * avail[e] for e, v in w.items())


def synthesize(text: str, gpt_latent: np.ndarray, spk_emb: np.ndarray,
               lang: str = config.TGT_LANG, speed: float = 1.0, temperature: float = 0.65,
               top_p: float = 0.85, top_k: int = 50, repetition_penalty: float = 5.0) -> np.ndarray:
    """전체 문장 합성. 생성 설정(temperature 등)은 말의 흐름·쉼에 영향을 준다 (scripts/eval_synthesis.py 로 비교)."""
    import torch
    m = load()
    dev = next(m.parameters()).device
    out = m.inference(
        text, lang,
        torch.as_tensor(gpt_latent).to(dev), torch.as_tensor(spk_emb).to(dev),
        temperature=temperature, speed=float(speed), enable_text_splitting=True,
        repetition_penalty=repetition_penalty, top_p=top_p, top_k=top_k,
    )
    return np.asarray(out["wav"], dtype=np.float32)


def stream(text: str, gpt_latent: np.ndarray, spk_emb: np.ndarray,
           lang: str = config.TGT_LANG, speed: float = 1.0):
    """청크 단위 스트리밍 합성 (첫 소리까지의 지연 단축용)."""
    import torch
    m = load()
    dev = next(m.parameters()).device
    for chunk in m.inference_stream(text, lang, torch.as_tensor(gpt_latent).to(dev),
                                    torch.as_tensor(spk_emb).to(dev), speed=float(speed),
                                    enable_text_splitting=True, stream_chunk_size=20):
        yield chunk.cpu().numpy().astype(np.float32)


def prepare_text(text: str) -> str:
    """XTTS가 쉬어 버리는 기호 정리: 말줄임표 → 쉼표, 이름 하이픈 제거(Hyun-seo → Hyunseo)."""
    import re
    t = re.sub(r"\s*(\.\.\.|…)\s*", ", ", text)
    t = re.sub(r"\b([A-Z][a-z]+)-([a-z]+)\b", r"\1\2", t)
    t = re.sub(r",\s*([.!?])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip(" ,")


def target_en_rate(ko_rate_ratio: float, transfer: bool = True) -> float:
    """목표 영어 말 속도(음절/초).
    한국어 속도를 그대로 옮기지 않고, '평소 대비 몇 % 빨랐나'만 영어의 자연스러운 속도에 곱한다.
    (한국어 음절은 단순해서 초당 음절 수가 많고, 영어 음절은 복잡해서 적다 → 언어별 기준선이 다름)"""
    ratio = 1.0 + (config.RATE_TRANSFER * (ko_rate_ratio - 1.0) if transfer else 0.0)
    return float(np.clip(config.EN_NATURAL_RATE * ratio, config.EN_NATURAL_RATE * 0.8, config.EN_NATURAL_RATE * 1.3))


def speed_for(target_rate: float, en_base: dict | None) -> float:
    """XTTS speed = 목표 속도 / 이 화자 목소리의 XTTS 기본 속도(등록 때 영어 기준 문장으로 측정)."""
    base = (en_base or {}).get("speech_rate") or config.EN_NATURAL_RATE / config.XTTS_DEFAULT_SLOWNESS
    return float(np.clip(target_rate / base, 0.9, 1.6))


def match_rate(wav: np.ndarray, text: str, target_rate: float, sr: int = config.TTS_SAMPLE_RATE):
    """폐루프: 합성된 영어의 실제 속도를 재고, 목표보다 느리면 음높이는 그대로 두고 속도만 높인다."""
    import librosa
    y16 = librosa.resample(wav, orig_sr=sr, target_sr=config.SAMPLE_RATE)
    got = P.extract(y16, text=text, lang="en").speech_rate
    if not got:
        return wav, None
    stretch = float(np.clip(target_rate / got, 0.9, 1.25))
    if abs(stretch - 1) > 0.04:
        wav = librosa.effects.time_stretch(wav, rate=stretch).astype(np.float32)
    return wav, round(got, 2)


def expected_latent_pitch(stats: dict, scores: dict) -> float:
    """감정 latent 혼합만으로 이미 생기는 피치 변화(반음) 추정 → 피치 보정에서 중복으로 올리지 않게."""
    base = stats.get("neutral", {}).get("f0_mean_st", 0)
    return float(sum(w * (stats[e]["f0_mean_st"] - base) for e, w in scores.items() if e in stats))


def gain_only(chunk: np.ndarray, energy_delta_db: float, base_gain: float = 1.0) -> np.ndarray:
    """스트리밍용: 청크마다 일정한 게인만 적용 (전체 길이를 몰라도 되는 처리).
    base_gain 은 이 화자의 영어 기준 음성을 -20 dBFS로 맞추는 배율(등록 때 계산)."""
    g = 10 ** (float(np.clip(0.5 * energy_delta_db, -6, 6)) / 20) * base_gain
    return np.clip(chunk * g, -0.99, 0.99).astype(np.float32)


def apply_prosody(wav: np.ndarray, target_pitch_delta_st: float, en_base: dict | None,
                  energy_delta_db: float, sr: int = config.TTS_SAMPLE_RATE) -> tuple[np.ndarray, dict]:
    """합성 결과의 피치·음량을 원 발화의 변화량에 맞춘다 (폐루프 보정)."""
    import librosa
    info = {"pitch_shift_st": 0.0, "gain_db": 0.0}
    if en_base and en_base.get("f0_mean_st") and abs(target_pitch_delta_st) > 0.3:
        y16 = librosa.resample(wav, orig_sr=sr, target_sr=config.SAMPLE_RATE)
        cur = P.extract(y16).f0_mean_st
        if cur:
            target = en_base["f0_mean_st"] + target_pitch_delta_st
            shift = config.PITCH_TRANSFER * (target - cur)
            shift = float(np.clip(shift, -config.MAX_PITCH_SHIFT_ST, config.MAX_PITCH_SHIFT_ST))
            if abs(shift) > 0.25:
                wav = librosa.effects.pitch_shift(wav, sr=sr, n_steps=shift)
                info["pitch_shift_st"] = round(shift, 2)
    # 음량: 기본 -20 dBFS 정규화 후 원 발화의 음량 변화 일부 반영
    rms = np.sqrt(np.mean(wav ** 2)) + 1e-8
    gain = float(np.clip(0.5 * energy_delta_db, -6, 6))
    wav = wav * (10 ** ((-20 + gain) / 20) / rms)
    info["gain_db"] = round(gain, 2)
    peak = np.abs(wav).max()
    if peak > 0.99:
        wav = wav * (0.99 / peak)
    return wav.astype(np.float32), info
