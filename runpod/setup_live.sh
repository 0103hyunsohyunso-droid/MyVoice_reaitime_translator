#!/usr/bin/env bash
# (Pod) 실시간 번역기(B 경로)용 가벼운 파이썬 환경 만들기 → /root/live_venv
#
# 왜 따로?  /workspace(네트워크 볼륨)에 있는 기존 환경은 작은 파일이 많아 'import' 만 2분 걸린다.
#          실시간 서버는 Pod 자체 디스크(/root)에 두고, torch 는 Pod 이미지에 이미 깔린 것(2.9.1)을 그대로 쓴다.
#          (/root 는 Pod 을 새로 만들면 지워지므로 그때마다 이 스크립트를 다시 실행 — 1~3분)
# 사용:  bash runpod/setup_live.sh
set -e
V=/root/live_venv
if [ -x "$V/bin/python" ] && "$V/bin/python" -c "import munch, einops, librosa, google.genai, fastapi" 2>/dev/null; then
  echo "[setup_live] 이미 설치돼 있음: $V"; exit 0
fi
python3 -m venv --system-site-packages "$V"
"$V/bin/pip" install -q --upgrade pip
# torch 가 다른 버전으로 몰래 바뀌지 않게 고정 (2026-12-04 Seed-VC 설치 때 겪은 문제)
printf "torch==2.9.1\ntorchaudio==2.9.1\ntransformers==4.57.3\n" > /root/live_constraints.txt
"$V/bin/pip" install -q -c /root/live_constraints.txt \
  numpy scipy librosa soundfile pyyaml munch einops huggingface_hub transformers==4.57.3 \
  google-genai fastapi "uvicorn[standard]" python-multipart websockets
# descript-audio-codec(dac)는 깔지 않는다: Seed-VC 는 dac 의 VectorQuantize 하나만 import 하는데
# 우리 설정(vector_quantize: false)에선 쓰지 않고, dac 는 tensorboard·protobuf<3.20 등 큰 의존성을 끌어온다.
# → pipeline/vc_stream.py 가 빈 껍데기 모듈로 대신한다. (예전에 잘못 깔린 것이 있으면 지움)
"$V/bin/pip" uninstall -y -q descript-audio-codec descript-audiotools 2>/dev/null || true
"$V/bin/python" - <<'EOF'
import torch, munch, einops, librosa, google.genai, fastapi
print("[setup_live] 완료 · torch", torch.__version__, "· GPU", torch.cuda.is_available())
EOF
