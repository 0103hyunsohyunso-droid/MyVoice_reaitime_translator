#!/usr/bin/env bash
# (Mac) Pod 의 영상 더빙 결과(/root/work/dub/*)를 out/dub 로 받아 들어 보기 페이지를 다시 만들기
#   /root/work 는 Pod 컨테이너 디스크라 Pod 을 끄면 사라짐 → 끄기 전에 받기. out/dub · out/dub_scenes 는 git 에 안 올라감
#
# 사용:  bash runpod/dub_pull.sh <user@ip> <ssh 포트> [결과 이름 ...]
#   예)  bash runpod/dub_pull.sh root@<IP> <포트>                 # 전부
#        bash runpod/dub_pull.sh root@<IP> <포트> clip_en         # 하나만
# 열기:  open -a "Google Chrome" out/dub/index.html
set -e
cd "$(dirname "$0")/.."
DEST="$1"; PORT="$2"; shift 2 || true
if [ -z "$DEST" ] || [ -z "$PORT" ]; then sed -n '2,8p' "$0"; exit 1; fi
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
mkdir -p out/dub out/dub_scenes
# 결과 폴더 전부 + 연습 장면은 영상 · 정답만 (장면 소리 원본은 안 받음)
ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new "$DEST" bash -s -- "$@" <<'EOF' | tar xf - -C out
cd /root/work
names=("$@"); [ ${#names[@]} -eq 0 ] && names=($(ls dub))
files=()
for n in "${names[@]}"; do
  [ -f "dub/$n/lines.json" ] && files+=("dub/$n")
  for f in scene.mp4 truth.json; do [ -f "dub_scenes/$n/$f" ] && files+=("dub_scenes/$n/$f"); done
done
tar cf - "${files[@]}"
EOF
python3 -m pipeline.dub_page out/dub
du -sh out/dub out/dub_scenes
