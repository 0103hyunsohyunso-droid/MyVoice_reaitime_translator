#!/usr/bin/env bash
# (Pod) v2 비교 실험을 순서대로 한 번에: 설치 → 문장 분할 → v1 기준선 → Qwen3-TTS 제로샷 → Seed-VC 학습(+변환)
#
# 사용 (Mac에서 Gemini 키를 파일에 남기지 않고 넘기며 백그라운드 실행):
#   security find-generic-password -s GEMINI_API_KEY -w | ssh ... \
#     'read -r GEMINI_API_KEY; export GEMINI_API_KEY; cd /workspace/myvoice && nohup bash runpod/v2_pipeline.sh > logs/v2.log 2>&1 &'
# 단계 고르기:  STEPS="v1 qwen" bash runpod/v2_pipeline.sh     (기본: setup corpus profile v1 qwen vc)
# 진행 보기:    tail -f logs/v2.log
set -e
cd "$(dirname "$0")/.."
mkdir -p logs out
echo $$ > logs/v2.pid    # runpod/autostop.sh 가 이 번호로 '끝났는지' 확인
STEPS="${STEPS:-setup corpus profile v1 qwen vc}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
stamp() { echo; echo "===== [$(date +%H:%M:%S)] $* ====="; }

if has setup; then
  stamp "1. 기본 환경 설치 (XTTS·Whisper 등)"
  bash runpod/setup.sh
  source "${MYVOICE_VENV:-/workspace/venv}/bin/activate" 2>/dev/null || true
  pip install -q sacrebleu
fi
source runpod/env.sh

if has corpus && [ ! -f data/corpus/hyunseo/test.csv ]; then
  stamp "2. 녹음 19개 → 문장 단위 학습 데이터"
  python scripts/prep_corpus.py --src voice_corpus
fi

# 12-09 이현서_ft → 이현서 로 이름 바꿈 (옛 이름도 같은 폴더로 찾음, pipeline/profile.py RENAMED). 바뀐 폴더가 있으면 다시 만들지 않음
if has profile && [ ! -d "profiles/이현서_ft" ] && [ ! -f "profiles/이현서/ft_voice/ref.wav" ]; then
  stamp "3. 파인튜닝 모델(ft_all)용 프로필 만들기"
  python scripts/make_profile.py --ft models/ft_all.pth --name 이현서_ft --clips profiles/이현서/clips
fi

if has v1; then
  # 키 값 자체는 절대 출력하지 않는다 (예전 줄 ${GEMINI_API_KEY:-…} 는 키가 있으면 키를 그대로 찍는 버그였음)
  if [ -n "$GEMINI_API_KEY" ]; then KEYMSG="있음"; else KEYMSG="없음 → 로컬 번역"; fi
  stamp "4. v1 기준선: 지금 파이프라인으로 T 한국어 10문장 번역 (Gemini 키: $KEYMSG)"
  MYVOICE_XTTS_FT=models/ft_all.pth python scripts/s2st_v1.py --profile 이현서_ft
fi

if has qwen; then
  stamp "5. Qwen3-TTS 제로샷 (전용 가상환경 /workspace/venv_qwen)"
  QV=/workspace/venv_qwen
  if [ ! -f "$QV/bin/activate" ]; then
    python3 -m venv --system-site-packages "$QV"
    "$QV/bin/pip" install -q -U qwen-tts soundfile librosa
    "$QV/bin/pip" install -q -e . --no-deps
  fi
  PYTHONPATH="$(pwd)" "$QV/bin/python" scripts/tts_qwen3.py --tag qwen_zs
fi

if has vc; then
  stamp "6. Seed-VC 내 목소리 학습 (+ Gemini 결과가 있으면 변환)"
  bash scripts/vc_seedvc.sh gemini_live 1000 300
fi

stamp "끝. 채점: python scripts/eval_s2st.py"
