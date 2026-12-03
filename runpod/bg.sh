#!/usr/bin/env bash
# 오래 걸리는 작업을 백그라운드로 실행 (브라우저·터미널을 닫아도 계속 돌아감)
# 사용법:  bash runpod/bg.sh <이름> <명령...>
#   예)    bash runpod/bg.sh ft_all python scripts/finetune_xtts.py --tag all --epochs 10
# 로그 보기:  tail -f logs/<이름>.log   (Ctrl+C 는 로그 보기만 멈춤, 작업은 계속)
# 작업 멈추기: kill $(cat logs/<이름>.pid)
set -e
cd "$(dirname "$0")/.."
if [ $# -lt 2 ]; then sed -n '2,7p' "$0"; exit 1; fi
NAME="$1"; shift
mkdir -p logs
source runpod/env.sh
export PYTHONUNBUFFERED=1   # 로그가 바로바로 파일에 써지게
nohup "$@" > "logs/$NAME.log" 2>&1 < /dev/null &   # 입력을 끊어 두어야 SSH로 실행해도 바로 돌아옴
echo $! > "logs/$NAME.pid"
echo "시작: $NAME (PID $!)"
echo "로그 보기: tail -f logs/$NAME.log"
