"""전역 설정. 환경변수로 덮어쓸 수 있다."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = Path(os.getenv("MYVOICE_PROFILE_DIR", ROOT / "profiles"))
LOG_DIR = Path(os.getenv("MYVOICE_LOG_DIR", ROOT / "logs"))
CORPUS_DIR = Path(os.getenv("MYVOICE_CORPUS_DIR", ROOT / "data" / "corpus"))   # 문장 단위 학습 데이터
MODEL_DIR = Path(os.getenv("MYVOICE_MODEL_DIR", ROOT / "models"))              # 파인튜닝 결과 ft_*.pth
# 학습 중간 체크포인트(실행 하나에 수 GB). 영구 볼륨을 아끼려고 기본은 홈 폴더
# (RunPod에서는 Pod를 끄면 지워지는 컨테이너 디스크). 최종 결과만 MODEL_DIR에 남긴다.
RUN_DIR = Path(os.getenv("MYVOICE_RUN_DIR", Path.home() / "myvoice_runs"))
CACHE_DIR = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))           # 모델 다운로드 캐시

SAMPLE_RATE = 16000          # 입력(마이크/STT/특징 추출) 샘플레이트
TTS_SAMPLE_RATE = 24000      # XTTS 출력 샘플레이트

SRC_LANG = os.getenv("MYVOICE_SRC_LANG", "ko")
TGT_LANG = os.getenv("MYVOICE_TGT_LANG", "en")

# 모델 선택
WHISPER_MODEL = os.getenv("MYVOICE_WHISPER", "large-v3-turbo")   # CPU 테스트는 "small"
TRANSLATOR = os.getenv("MYVOICE_TRANSLATOR", "gemini")          # gemini | openai | echo
GEMINI_MODEL = os.getenv("MYVOICE_GEMINI_MODEL", "gemini-flash-lite-latest")  # 가장 빠른 최신 Flash-Lite
GEMINI_TIMEOUT_MS = int(os.getenv("MYVOICE_GEMINI_TIMEOUT_MS", "3000"))  # Gemini 응답을 기다리는 최대 시간
GEMINI_COOLDOWN_S = 30          # Gemini 실패 후 이 시간 동안은 바로 로컬 번역 사용
LOCAL_MT_MODEL = os.getenv("MYVOICE_LOCAL_MT", "Helsinki-NLP/opus-mt-ko-en")  # GPU 로컬 번역(대비책)
OPENAI_MODEL = os.getenv("MYVOICE_OPENAI_MODEL", "gpt-4o-mini")
XTTS_FT = os.getenv("MYVOICE_XTTS_FT", "")   # 화자 맞춤 파인튜닝 가중치(.pth). 비우면 기본 XTTS-v2
EMOTION_BACKEND = os.getenv("MYVOICE_EMOTION", "hybrid")       # prosody | emotion2vec | hybrid
HYBRID_E2V_WEIGHT = float(os.getenv("MYVOICE_HYBRID_W", "0.6"))  # hybrid에서 emotion2vec 비중

# 지원 감정 (등록 대본과 1:1 대응)
EMOTIONS = ["neutral", "happy", "sad", "angry"]

# VAD(발화 구간 검출) 파라미터
VAD_FRAME_MS = 30
VAD_SILENCE_END_MS = 600      # 이만큼 조용하면 발화 끝으로 판단
VAD_MIN_SPEECH_MS = 400
VAD_MAX_SPEECH_S = 15

# 운율 전이(prosody transfer) 강도 0~1
PITCH_TRANSFER = float(os.getenv("MYVOICE_PITCH_TRANSFER", "0.7"))
RATE_TRANSFER = float(os.getenv("MYVOICE_RATE_TRANSFER", "0.6"))
MAX_PITCH_SHIFT_ST = 3.0      # 최대 피치 이동(반음)

# 영어 말 속도: 자연스러운 대화체 기준 (음절/초, 이 프로젝트의 음절 계산 방식 기준)
EN_NATURAL_RATE = float(os.getenv("MYVOICE_EN_RATE", "4.6"))
XTTS_DEFAULT_SLOWNESS = 1.15    # 화자 기준선이 없을 때 XTTS 기본 속도 추정치
STREAM = os.getenv("MYVOICE_STREAM", "1") == "1"   # 청크 단위 스트리밍 재생


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
