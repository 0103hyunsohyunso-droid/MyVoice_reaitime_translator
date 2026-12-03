#!/usr/bin/env bash
# (Mac에서) RunPod에 올릴 myvoice.zip 만들기:  bash runpod/pack.sh
# 코드 + 대본 + 원본 녹음(voice_corpus)을 한 파일로. 학습 결과·캐시·보관(archive) 파일은 뺀다.
# Pod에서:  cd /workspace && unzip -o myvoice.zip && cd myvoice && bash runpod/setup.sh
set -e
cd "$(dirname "$0")/.."
NAME="$(basename "$(pwd)")"
cd ..
rm -f "$NAME/myvoice.zip"
zip -qr "$NAME/myvoice.zip" "$NAME" \
  -x "$NAME/myvoice.zip" "$NAME/archive/*" "$NAME/*.pdf" "*/.DS_Store" "*/__pycache__/*" "*.egg-info/*" \
     "$NAME/.pytest_cache/*" "$NAME/models/*" "$NAME/data/corpus/*" "$NAME/logs/*" "$NAME/eval_sim*" \
     "$NAME/test_wavs/*" "$NAME/results.html" "$NAME/eval_real/*" "$NAME/accounts.json*"
echo "만듦: $NAME/myvoice.zip ($(du -h "$NAME/myvoice.zip" | cut -f1))"
[ "$NAME" = myvoice ] || echo "[!] 폴더 이름이 '$NAME' 이라 압축을 풀면 $NAME/ 폴더가 생겨요"
