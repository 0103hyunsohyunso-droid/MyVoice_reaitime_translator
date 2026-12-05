#!/usr/bin/env bash
# (Mac) Pod 실험을 지켜보다가 '단계가 바뀌거나 · 멈추거나 · MAX_MIN 분이 지나면' 요약을 출력하고 끝난다.
#   → Claude 가 백그라운드로 돌려 두면, 끝날 때 깨어나서 사용자에게 알린다.
# 사용:  bash runpod/watch.sh <user@ip> <ssh 포트> [MAX_MIN=20]
# 주의:  반드시 bash 로 실행 (zsh 는 $변수를 단어로 안 쪼개서 상태 판정이 안 됨 — 2026-12-04 에 이것 때문에 1시간 넘게 못 깨어남)
DEST="$1"; PORT="$2"; MAX_MIN="${3:-20}"
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
T() { perl -e 'alarm shift; exec @ARGV' "$@"; }     # ssh 가 응답 없이 멈추면 60초 뒤 끊기
S=(ssh -i "$KEY" -p "$PORT" -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o BatchMode=yes "$DEST")
Q='cd /workspace/myvoice; echo "$(grep -c "^=====" logs/v2.log) $(kill -0 $(cat logs/v2.pid) 2>/dev/null && echo run || echo done)"'

N0=""
for k in 1 2 3 4 5; do
  read -r N0 _ <<< "$(T 60 "${S[@]}" "$Q" 2>/dev/null)"
  [[ "$N0" =~ ^[0-9]+$ ]] && break; sleep 20
done
D=0; WHY="${MAX_MIN}분 정기 확인"
for i in $(seq 1 $((MAX_MIN * 2))); do
  sleep 30
  read -r N ST <<< "$(T 60 "${S[@]}" "$Q" 2>/dev/null)"
  [[ "$N" =~ ^[0-9]+$ ]] || continue
  if [ "$N" != "$N0" ]; then WHY="단계 바뀜"; break; fi
  if [ "$ST" = "done" ]; then D=$((D + 1)); if [ $D -ge 2 ]; then WHY="멈춤/끝"; break; fi; else D=0; fi
done
echo "[깨운 이유] $WHY · $(date '+%H:%M')"
T 60 "${S[@]}" 'cd /workspace/myvoice; kill -0 $(cat logs/v2.pid) 2>/dev/null && echo "[상태] 실행 중" || echo "[상태] 멈춤/끝"
grep -E "^=====|Error|Traceback|RTF|저장" logs/v2.log | grep -v -i warn | tail -8; echo ...
grep -v -i -E "warn|deprecat|it/s\]|s/it\]|%\|" logs/v2.log | tail -10'
