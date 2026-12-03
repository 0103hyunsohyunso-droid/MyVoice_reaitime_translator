# 환경 설정 불러오기:  source runpod/env.sh
#   - 가상환경 켜기 (패키지가 /workspace 에 있어서 Pod를 꺼도 남음)
#   - 모델 다운로드 캐시를 /workspace 로 (XTTS·Whisper·emotion2vec 등 수 GB를 매번 다시 받지 않게)
# runpod/setup.sh 를 한 번 실행하면 새 터미널에서는 자동으로 불러와져요.
# scripts/run_server.sh, runpod/bg.sh 도 알아서 불러와요.

if [ -d /workspace ]; then   # RunPod: /workspace 만 영구 저장소
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/workspace/.cache}"
  export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
  export TTS_HOME="${TTS_HOME:-$XDG_CACHE_HOME/tts}"
  export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$XDG_CACHE_HOME/modelscope}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$XDG_CACHE_HOME/pip}"
  MYVOICE_VENV="${MYVOICE_VENV:-/workspace/venv}"
fi
if [ -n "$MYVOICE_VENV" ] && [ -f "$MYVOICE_VENV/bin/activate" ] && [ "$VIRTUAL_ENV" != "$MYVOICE_VENV" ]; then
  source "$MYVOICE_VENV/bin/activate"
fi

# SSH로 접속하면 Pod 설정의 환경변수(GEMINI_API_KEY 등)가 안 보이는 경우가 있어 컨테이너 환경에서 가져온다
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' _kv; do
    case "$_kv" in
      GEMINI_API_KEY=*|OPENAI_API_KEY=*|MYVOICE_*=*)
        _k="${_kv%%=*}"; [ -z "${!_k}" ] && export "$_kv" ;;
    esac
  done < /proc/1/environ
  unset _kv _k
fi

export COQUI_TOS_AGREED=1     # XTTS-v2 비상업 라이선스(CPML) 동의

# ---- 자주 바꾸는 설정 (필요하면 주석을 풀거나, 명령 앞에 붙여서 실행) ----
# export MYVOICE_XTTS_FT=models/ft_all.pth   # 파인튜닝한 목소리 모델 사용
# export MYVOICE_WHISPER=small               # STT를 더 빠르게 (정확도는 낮아짐)
# export MYVOICE_EMOTION=prosody             # 감정 인식: prosody | emotion2vec | hybrid(기본)
# GEMINI_API_KEY 는 여기에 쓰지 말고 RunPod Pod 설정의 Environment Variables 에 넣으세요.
