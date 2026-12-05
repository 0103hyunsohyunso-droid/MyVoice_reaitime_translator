"""사전 등록 → 화자/감정 프로필(.npy) 생성 및 로드.

profiles/<이름>/
  speaker_embedding.npy        음색 벡터 (모든 등록 음성 평균)
  gpt_latent_<감정>.npy        감정별 스타일 벡터
  prosody.json                 감정별 운율 통계 + 기준선(neutral) + 영어 출력 기준선
  clips/<감정>_<n>.wav         원본 등록 음성
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from . import prosody as P

# 등록 대본: 감정마다 10~20초 분량. 지시문에 맞춰 연기하듯 읽으면 된다.
ENROLL_SCRIPT = {
    "neutral": {
        "label": "평온하게 (진지한 어조)",
        "text": "안녕하세요. 지금부터 제 목소리를 사전 등록하도록 하겠습니다. "
                "이렇게 대본을 읽으며 등록을 마치면, 제 목소리와 감정이 담겨서 다른 언어로 나온다고 합니다. "
                "오늘 회의는 오후 세 시에 시작하고, 자료는 미리 메일로 보내 드리겠습니다.",
    },
    "happy": {
        "label": "기쁘게 (밝고 신난 어조)",
        "text": "아! 이렇게 되면 해외 교수님과의 미팅에서도 기계음이 아닌, 제 목소리가 그대로 나오겠네요! "
                "이 기술 정말 신기한데요? 하하하! 너무 기대돼요! 오늘 정말 좋은 소식을 들었어요!",
    },
    "sad": {
        "label": "슬프게 (힘없고 느린 어조)",
        "text": "아쉽게도 이번에는 함께하지 못하게 되었어요. 오랫동안 준비했는데 결과가 좋지 않아서 마음이 무겁네요. "
                "그래도 다음에는 꼭 다시 만날 수 있으면 좋겠어요.",
    },
    "angry": {
        "label": "화난 어조 (단호하고 강하게)",
        "text": "이건 정말 말이 안 됩니다. 몇 번이나 말씀드렸는데 왜 아직도 그대로인가요? "
                "지금 당장 확인해 주세요. 더 이상은 기다릴 수 없습니다.",
    },
}

# 출력(영어) 쪽 감정 평가 기준선을 만들 때 쓰는 중립 문장
EN_BASELINE_TEXT = ("Hello. I am going to register my voice now. "
                    "The meeting starts at three in the afternoon, and I will send the materials by email in advance.")


def _safe(name: str) -> str:
    name = unicodedata.normalize("NFC", name)  # Drive/macOS는 한글 파일명을 NFD로 돌려줌
    s = re.sub(r"[^0-9A-Za-z가-힣_-]", "_", name.strip())[:40]
    return s or "user"


def profile_dir(name: str) -> Path:
    safe = _safe(name)
    d = config.PROFILE_DIR / safe
    if not d.exists() and config.PROFILE_DIR.exists():  # macOS·Drive에서 온 폴더는 한글이 NFD(분해형)일 수 있음
        for c in config.PROFILE_DIR.iterdir():
            if unicodedata.normalize("NFC", c.name) == safe:
                return c
    return d


def list_profiles() -> list[dict]:
    out = []
    if config.PROFILE_DIR.exists():
        for d in sorted(config.PROFILE_DIR.iterdir()):
            if (d / "speaker_embedding.npy").exists():
                pj = json.loads((d / "prosody.json").read_text()) if (d / "prosody.json").exists() else {}
                out.append({"name": unicodedata.normalize("NFC", d.name), "emotions": pj.get("emotions", [])})
    return out


def save_clip(name: str, emotion: str, y: np.ndarray, sr: int, gain_db: float | None = None) -> Path:
    """gain_db: 저장 전에 소리를 키운 양(dB). 옆에 <감정>_<n>.json 으로 적어 두고, 운율 기준선은 원래 크기로 계산한다."""
    d = profile_dir(name) / "clips"
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob(f"{emotion}_*.wav")))
    p = d / f"{emotion}_{n}.wav"
    sf.write(p, y, sr)
    side = p.with_suffix(".json")
    if gain_db:
        side.write_text(json.dumps({"gain_db": round(float(gain_db), 2)}))
    elif side.exists():
        side.unlink()
    return p


def clip_gain_db(path) -> float:
    """등록 녹음을 저장할 때 키운 양(dB). 기록이 없으면 0 (크기를 바꾸지 않은 녹음)."""
    side = Path(path).with_suffix(".json")
    try:
        return float(json.loads(side.read_text()).get("gain_db", 0.0)) if side.exists() else 0.0
    except (ValueError, OSError):
        return 0.0


def prosody_stats(paths: list, text: str = "") -> dict:
    """등록 녹음들의 운율 평균 (감정 판단 기준선).
    음량은 '키우기 전 원래 크기'로 되돌린다: 등록 녹음은 저장할 때 말소리 −18 dBFS 로 키우지만
    (server.enroll_clip → voice_learn.normalize) 실시간 음성은 마이크 크기 그대로 들어오기 때문.
    안 되돌리면 평소처럼 말해도 기준선보다 약 15 dB 작게 잡혀 '작고 힘없음 = 슬픔'으로 읽힌다
    (2026-12-05 이현서 앱 마이크 녹음 20개: 평온 5개 중 4개 → 1개)."""
    import librosa
    from . import voice_learn
    ys = [librosa.load(p, sr=config.SAMPLE_RATE)[0] for p in paths]
    pros = [P.extract(y, text=text) for y in ys]
    gains = [clip_gain_db(p) for p in paths]
    for p, y, g in zip(paths, ys, gains):
        if not g and abs(voice_learn.quality(y)["speech_db"] - voice_learn.TARGET_DB) < 0.5:
            print(f"[profile] 주의: {Path(p).name} 는 크기를 맞춰 저장됐는데 원래 크기 기록이 없어요 "
                  f"→ 감정 판단 기준 음량이 틀릴 수 있어요. 다시 녹음하면 고쳐져요.", flush=True)
    st = {k: float(np.mean([getattr(p, k) or 0 for p in pros]))
          for k in ("f0_mean_st", "f0_std_st", "f0_range_st", "f0_mean_hz",
                    "energy_db", "energy_std_db", "speech_rate")}
    st["energy_db"] -= float(np.mean(gains))
    return st


def build(name: str, with_en_baseline: bool = True, neutral_refs: list[str] | None = None) -> dict:
    """저장된 등록 음성으로 프로필 벡터를 계산해 .npy 로 저장.

    neutral_refs: 고음질 참조 음성(예: 학습 코퍼스 문장)을 주면 평온(neutral) 스타일 벡터와 음색 벡터를
                  거기서 뽑는다. 감정별 벡터와 운율 기준선은 그대로 등록 음성(clips)에서 — 실시간 입력과
                  같은 마이크 조건이어야 감정 판단 기준선이 맞기 때문.
    지금 로드된 XTTS 가중치(config.XTTS_FT)로 계산하므로, 앱도 같은 가중치로 실행해야 한다."""
    import os

    from . import tts
    import librosa

    d = profile_dir(name)
    clips = sorted((d / "clips").glob("*.wav"))
    if not clips:
        raise ValueError("등록 음성이 없습니다")
    by_emo: dict[str, list[Path]] = {}
    for c in clips:
        by_emo.setdefault(c.stem.rsplit("_", 1)[0], []).append(c)
    if "neutral" not in by_emo:
        raise ValueError("평온한(neutral) 등록 음성은 꼭 필요합니다 (감정 판단의 기준선)")

    stats = {}
    spk_all = []
    for emo, paths in by_emo.items():
        use_refs = emo == "neutral" and bool(neutral_refs)
        gpt, spk = tts.conditioning_from_files(neutral_refs if use_refs else [str(p) for p in paths])
        np.save(d / f"gpt_latent_{emo}.npy", gpt)
        if use_refs or not neutral_refs:  # 고음질 참조가 있으면 음색은 그것만 사용
            spk_all.append(spk)
        # 운율 통계: 대본 텍스트를 알기 때문에 말 속도까지 계산 가능 (음량은 키우기 전 원래 크기로)
        stats[emo] = prosody_stats(paths, ENROLL_SCRIPT.get(emo, {}).get("text", ""))
    spk = np.mean(spk_all, axis=0)
    np.save(d / "speaker_embedding.npy", spk)

    meta = {"emotions": sorted(by_emo), "stats": stats, "baseline": stats["neutral"],
            "xtts_ft": os.path.basename(config.XTTS_FT) if config.XTTS_FT else None,
            "neutral_refs": [os.path.basename(p) for p in neutral_refs] if neutral_refs else None}

    if with_en_baseline:  # 같은 목소리로 영어 중립 문장을 합성해 출력 쪽 기준선 확보
        wav = tts.synthesize(EN_BASELINE_TEXT, np.load(d / "gpt_latent_neutral.npy"), spk)
        sf.write(d / "en_baseline.wav", wav, config.TTS_SAMPLE_RATE)
        y16 = librosa.resample(wav, orig_sr=config.TTS_SAMPLE_RATE, target_sr=config.SAMPLE_RATE)
        meta["en_baseline"] = P.extract(y16, text=EN_BASELINE_TEXT, lang="en").to_dict()

    (d / "prosody.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


class Profile:
    def __init__(self, name: str):
        d = profile_dir(name)
        self.name = d.name
        self.speaker_embedding = np.load(d / "speaker_embedding.npy")
        self.latents = {p.stem.replace("gpt_latent_", ""): np.load(p) for p in d.glob("gpt_latent_*.npy")}
        meta = json.loads((d / "prosody.json").read_text())
        self.baseline = meta["baseline"]
        self.en_baseline = meta.get("en_baseline")
        self.stats = meta["stats"]
        self.xtts_ft = meta.get("xtts_ft")   # 이 프로필 벡터를 계산할 때 쓴 파인튜닝 가중치 (None = 기본 XTTS)
        self.stream_gain = 1.0
        wavp = d / "en_baseline.wav"
        if wavp.exists():  # 최신 측정 방식으로 영어 기준선 다시 계산 (말 속도·음량)
            import librosa
            y, sr = sf.read(wavp, dtype="float32")
            self.stream_gain = float(0.1 / (np.sqrt(np.mean(y ** 2)) + 1e-8))
            y16 = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)
            self.en_baseline = P.extract(y16, text=EN_BASELINE_TEXT, lang="en").to_dict()
