#!/usr/bin/env bash
# (Pod) 앱 서버 켜기: 휴대폰 앱(/app/) + 목소리 만들기·차례 통역(XTTS) + 동시통역(/ws/live).
#
# Mac 에서 (Gemini 키를 파일에 남기지 않고 넘기며 백그라운드 실행):
#   security find-generic-password -s GEMINI_API_KEY -w | ssh -i ~/.runpod/ssh/runpodctl-ssh-key -p <포트> root@<IP> \
#     'read -r GEMINI_API_KEY; export GEMINI_API_KEY; cd /workspace/myvoice && nohup bash runpod/live_server.sh > logs/live_server.log 2>&1 &'
# 다 켜졌는지:  grep "startup complete" logs/live_server.log   (큰 환경은 불러오기만 2분쯤 + 모델 준비)
# 주소:        https://<pod-id>-8000.proxy.runpod.net/app/
#
# MYVOICE_LIVE_ONLY=1 이면 예전처럼 가벼운 환경(/root/live_venv)으로 동시통역만 켠다
#   (빨리 켜지지만 목소리 만들기·차례 통역은 안 됨 → 새 사용자는 못 씀)
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" MYVOICE_LIVE_PRELOAD=1
# 키 값 자체는 절대 출력하지 않는다
if [ -n "$GEMINI_API_KEY" ]; then echo "[live_server] Gemini 키: 있음"; else echo "[live_server] Gemini 키: 없음 → 동시통역 안 됨"; fi

if [ "${MYVOICE_LIVE_ONLY:-0}" = 1 ]; then
  bash runpod/setup_live.sh
  export MYVOICE_WARMUP=0
  exec /root/live_venv/bin/uvicorn app.server:app --host 0.0.0.0 --port 8000
fi

source runpod/env.sh                          # /workspace/venv (XTTS·Whisper 등 전부 들어 있음)
python -c "import munch" 2>/dev/null || pip install -q munch    # Seed-VC 가 쓰는 작은 패키지 하나만 더
export MYVOICE_WARMUP="${MYVOICE_WARMUP:-1}"  # 차례 통역 모델(STT·번역·XTTS)도 미리 올림
exec python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
