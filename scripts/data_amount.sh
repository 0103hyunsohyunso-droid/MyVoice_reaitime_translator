#!/usr/bin/env bash
# 데이터 양 비교 실험: 1/3/5/10분 데이터로 각각 GPT 파인튜닝 → 목소리 유사도 평가 (ft_all = 15.3분과 함께)
# 실행:  bash runpod/bg.sh data_amount bash scripts/data_amount.sh     (4090 기준 약 40분)
# 결과:  models/ft_1m.pth … ft_10m.pth  +  eval_sim_amount/results.json
# 같은 순서로 섞은 문장의 앞부분만 쓰므로 1분 ⊂ 3분 ⊂ 5분 ⊂ 10분 ⊂ 전체 (검증·평가 문장은 모두 같음)
set -e
cd "$(dirname "$0")/.."
source runpod/env.sh
RUNS="${MYVOICE_RUN_DIR:-$HOME/myvoice_runs}"

# 데이터가 적을수록 에폭을 늘려 학습 step 수를 비슷하게 맞춤 (검증 손실이 가장 낮은 지점은 자동 선택)
for spec in 1:40 3:20 5:15 10:12; do
  m=${spec%%:*}; ep=${spec##*:}
  if [ -f "models/ft_${m}m.pth" ]; then echo "[skip] models/ft_${m}m.pth 이미 있음"; continue; fi
  echo "=== ${m}분 데이터 · ${ep}에폭 ==="
  python scripts/finetune_xtts.py --minutes "$m" --epochs "$ep"
  rm -rf "$RUNS/${m}m"   # 중간 체크포인트(실행 하나에 약 11GB) 정리 — 결과는 models/ft_${m}m.pth 에 있음
done

echo "=== 목소리 유사도 평가 ==="
python scripts/eval_similarity.py --out eval_sim_amount \
  --ft models/ft_1m.pth models/ft_3m.pth models/ft_5m.pth models/ft_10m.pth models/ft_all.pth
