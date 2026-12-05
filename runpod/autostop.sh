#!/usr/bin/env bash
# (Pod) 실험이 끝나면(성공이든 실패든) GRACE분 뒤 Pod 를 스스로 '정지(stop)' — Mac 이 잠들어도 요금이 계속 나가지 않게.
# 정지는 삭제가 아님: /workspace(결과·모델·로그)는 남고, 다시 켜서 받아올 수 있음 (정지 중엔 저장 공간 요금만).
#
# 사용 (v2_pipeline.sh 를 띄운 뒤):  nohup bash runpod/autostop.sh [GRACE분=60] > logs/autostop.log 2>&1 &
#   네트워크 볼륨 Pod 이면 앞에 AUTOSTOP_NETWORK_VOLUME=1 (정지가 안 되면 종료 — 데이터는 볼륨에 남음)
# 취소:  touch logs/keep_alive   (또는 pkill -f autostop.sh)
cd "$(dirname "$0")/.."
GRACE="${1:-60}"
# RunPod 가 컨테이너에 넣어 주는 'Pod 전용' 키·ID — ssh 세션 환경엔 없어서 1번 프로세스 환경에서 읽음 (화면에 출력 안 함)
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"

# v2_pipeline.sh 가 맨 처음 logs/v2.pid 에 자기 번호를 적음 → 그 프로세스가 끝날 때까지 대기
sleep 5
alive() { [ -f logs/v2.pid ] && kill -0 "$(cat logs/v2.pid)" 2>/dev/null; }
while true; do
  while alive; do sleep 30; done
  echo "[autostop] $(date '+%F %T') 실험 끝남 → ${GRACE}분 뒤 정지 (취소: touch logs/keep_alive)"
  sleep $((GRACE * 60))
  # 기다리는 사이 다음 실험(예: 모델이 늦게 도착해 시작한 v1)이 돌기 시작했으면 다시 기다림
  if alive; then echo "[autostop] 새 실험이 돌고 있음 → 다시 대기"; continue; fi
  break
done
if [ -f logs/keep_alive ]; then echo "[autostop] keep_alive 있음 → 정지 안 함"; exit 0; fi
echo "[autostop] $(date '+%F %T') Pod 정지"
runpodctl stop pod "$RUNPOD_POD_ID" && exit 0
# 네트워크 볼륨을 붙인 Pod 은 '정지'가 안 되고 '종료(remove)'만 될 수 있음.
# /workspace 가 네트워크 볼륨일 때만 종료: 결과·모델·가상환경은 전부 볼륨에 남고, 지워지는 건 컨테이너(OS 쪽)뿐.
if [ "${AUTOSTOP_NETWORK_VOLUME:-0}" = 1 ]; then
  echo "[autostop] 정지 실패 → 네트워크 볼륨 Pod 이라 종료 (데이터는 볼륨에 남음)"
  runpodctl remove pod "$RUNPOD_POD_ID"
fi
