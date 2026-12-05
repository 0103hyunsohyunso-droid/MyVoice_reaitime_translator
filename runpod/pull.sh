#!/usr/bin/env bash
# (Mac) Pod 에서 실험 결과(out/ 폴더: 합성 음성 · timings.json · summary)를 받아오기
#
# 사용:  bash runpod/pull.sh <user@ip> <ssh 포트> [폴더=out]
#   예)  bash runpod/pull.sh root@194.68.1.2 22042
#        bash runpod/pull.sh root@194.68.1.2 22042 logs
set -e
cd "$(dirname "$0")/.."
DEST="$1"; PORT="$2"; WHAT="${3:-out}"
if [ -z "$DEST" ] || [ -z "$PORT" ]; then sed -n '2,6p' "$0"; exit 1; fi
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new "$DEST" \
  "cd /workspace/myvoice && test -e '$WHAT' && tar cf - '$WHAT'" | tar xf -
echo "[pull] $WHAT 받음"
