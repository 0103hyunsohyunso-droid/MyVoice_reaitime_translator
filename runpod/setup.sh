#!/usr/bin/env bash
# RunPod 준비:  bash runpod/setup.sh
#   처음 한 번 → 가상환경 만들고 패키지 설치 (3~5분)
#   Pod를 껐다 켤 때마다 한 번 → ffmpeg만 다시 깔고 끝 (패키지는 /workspace 에 남아 있음, 30초 안쪽)
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VENV="${MYVOICE_VENV:-/workspace/venv}"

# 1) ffmpeg: m4a 녹음 읽기용. 시스템 패키지라 Pod를 끄면 지워져서 매번 확인
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[1/3] ffmpeg 설치"
  apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null
else
  echo "[1/3] ffmpeg 있음"
fi

# 2) 가상환경: /workspace 에 두어 Pod를 꺼도 남게. PyTorch는 템플릿에 깔린 것을 그대로 씀(--system-site-packages)
if [ -d /workspace ] && [ ! -f "$VENV/bin/activate" ]; then
  echo "[2/3] 가상환경 생성: $VENV"
  if ! python3 -m venv --system-site-packages "$VENV" 2>/dev/null; then
    rm -rf "$VENV"   # Ubuntu 24.04 등: venv 모듈이 별도 패키지 → 설치 후 재시도
    (apt-get update -qq && apt-get install -y -qq python3-venv) >/dev/null 2>&1 || true
    if ! python3 -m venv --system-site-packages "$VENV"; then
      echo "  [!] 가상환경 생성 실패 → 시스템 Python에 설치합니다 (Pod를 끄면 다시 설치 필요)"
      rm -rf "$VENV"
      export PIP_BREAK_SYSTEM_PACKAGES=1   # Ubuntu 24.04의 시스템 pip 설치 막힘 해제 (컨테이너 안이라 괜찮음)
    fi
  fi
elif [ -f "$VENV/bin/activate" ]; then
  echo "[2/3] 가상환경 있음: $VENV"
else
  echo "[2/3] /workspace 없음 → 지금 Python 그대로 사용"
fi
export MYVOICE_VENV="$VENV"
source runpod/env.sh
PY=python; command -v python >/dev/null 2>&1 || PY=python3

# 3) 패키지: requirements.txt / pyproject.toml 이 바뀌었을 때만 다시 설치
STAMP="${VIRTUAL_ENV:-/tmp}/.myvoice_installed"
cat requirements.txt pyproject.toml > /tmp/.myvoice_req_now
if cmp -s /tmp/.myvoice_req_now "$STAMP"; then
  echo "[3/3] 패키지 최신 상태"
else
  echo "[3/3] 패키지 설치 (처음엔 3~5분)"
  $PY -m pip install -q --upgrade pip
  $PY -m pip install -q -r requirements.txt
  $PY -m pip install -q -e . --no-deps    # pipeline/·app/ 을 어디서든 import 가능하게
  cp /tmp/.myvoice_req_now "$STAMP"
fi

# 새 터미널을 열면 자동으로 환경 불러오기 (~/.bashrc 도 Pod를 끄면 지워지므로 매번 추가)
LINE="source $ROOT/runpod/env.sh"
grep -qxF "$LINE" ~/.bashrc 2>/dev/null || echo "$LINE" >> ~/.bashrc

echo
$PY - <<'EOF' || true
import torch
ok = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if ok else "없음 (CPU) ← Pod GPU 설정 확인", "· PyTorch", torch.__version__)
EOF
echo
echo "준비 완료. 지금 이 터미널에서는 한 번만:  source runpod/env.sh"
echo "확인:  python -m pytest    (오프라인 테스트 7개)"
