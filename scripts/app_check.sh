#!/usr/bin/env bash
# (Mac) 앱에서 만든 목소리 점검을 한 번에: Pod에서 scripts/app_check.py 실행 → out/app_check 가져오기 → 페이지 만들고 열기.
#   bash scripts/app_check.sh <포트> <IP>                 # test* 중 아직 안 한 것 전부
#   bash scripts/app_check.sh <포트> <IP> test4,test5     # 이 프로필들
#   bash scripts/app_check.sh <포트> <IP> "--redo test3"  # 다시
# 포트·IP: runpodctl pod get <pod-id> 의 ssh 항목. Pod 서버가 켜져 있어도 됨 (따로 모델을 올려서 사람마다 약 1분).
set -euo pipefail
PORT="$1"; IP="$2"; WHO="${3:-}"
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
SSH=(ssh -o ConnectTimeout=20 -o ServerAliveInterval=15 -i "$KEY" -p "$PORT" "root@$IP")
cd "$(dirname "$0")/.."
# 최신 스크립트를 Pod에 올림 (코드는 Pod 저장 공간의 /workspace/myvoice 에 있음)
scp -q -o ConnectTimeout=20 -i "$KEY" -P "$PORT" scripts/app_check.py "root@$IP:/workspace/myvoice/scripts/app_check.py"
"${SSH[@]}" "cd /workspace/myvoice && PYTHONPATH=/workspace/myvoice HF_HUB_CACHE=/workspace/seed-vc/checkpoints/hf_cache \
  HF_HUB_OFFLINE=1 /workspace/venv/bin/python -u scripts/app_check.py $WHO 2>&1 | grep -E '^\[app_check\]|Error|Traceback' || true"
mkdir -p out/app_check
"${SSH[@]}" "cd /workspace/myvoice/out/app_check && tar cf - ." | tar xf - -C out/app_check
python3 scripts/app_check_page.py out/app_check
open out/app_check/index.html
