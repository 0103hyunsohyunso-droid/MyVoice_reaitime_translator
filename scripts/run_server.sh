#!/usr/bin/env bash
# 웹 앱 서버 실행:  bash scripts/run_server.sh
#   (처음이거나 Pod를 껐다 켰다면 먼저: bash runpod/setup.sh)
#   파인튜닝 목소리로:  MYVOICE_XTTS_FT=models/ft_all_dec.pth bash scripts/run_server.sh
# 접속: RunPod → Connect → HTTP Service [8000]  (https://<pod-id>-8000.proxy.runpod.net, 크롬)
set -e
cd "$(dirname "$0")/.."
source runpod/env.sh
PY=python; command -v python >/dev/null 2>&1 || PY=python3
if ! $PY -c "import importlib.util as u, sys; sys.exit(not (u.find_spec('TTS') and u.find_spec('faster_whisper')))"; then
  echo "[!] 패키지가 없어요. 먼저 실행: bash runpod/setup.sh"; exit 1
fi
if [ -z "$GEMINI_API_KEY" ] && [ "${MYVOICE_TRANSLATOR:-gemini}" = gemini ]; then
  echo "[!] GEMINI_API_KEY 없음 → 로컬 번역 모델(opus-mt)로만 번역해요"
fi
echo "모델 로딩 후 포트 ${PORT:-8000} 에서 서버가 열려요 (처음엔 모델 다운로드로 수 분)"
echo "'Application startup complete' 가 보이면 접속하세요"
exec $PY -m uvicorn app.server:app --host 0.0.0.0 --port "${PORT:-8000}"
