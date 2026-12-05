#!/usr/bin/env bash
# (Mac) 코드 · 녹음 · 평가용 실제 녹음 · (선택) 파인튜닝 모델을 RunPod Pod 의 /workspace/myvoice 로 올리기
#
# 사용:  bash runpod/push.sh <user@ip> <ssh 포트> [--model | --model-only]
#   예)  bash runpod/push.sh root@194.68.1.2 22042 --model
#   --model      : models/ft_all.pth (0.88GB, 포스터 93.2% 모델)도 올림 — 처음 한 번만
#   --model-only : 모델만 올림
# 접속 열쇠: ~/.runpod/ssh/runpodctl-ssh-key (runpodctl doctor 가 만든 것)
#
# 속도 메모 (2026-12-04 실측): 한국 → 유럽(EU-RO-1) Pod 은 ssh 한 줄기당 약 0.4MB/s 로 느림.
#   → 작은 파일들은 tar 하나로 묶어 Pod 의 컨테이너 디스크(/root)에 먼저 받은 뒤 풀고 (네트워크 볼륨에 바로 풀면 더 느림)
#   → 모델은 64MB 조각으로 나눠 8줄기 동시에 보낸 뒤 Pod 에서 이어 붙이고 sha256 으로 확인
set -e
cd "$(dirname "$0")/.."
DEST="$1"; PORT="$2"; MODEL="$3"
if [ -z "$DEST" ] || [ -z "$PORT" ]; then sed -n '2,12p' "$0"; exit 1; fi
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$DEST")

if [ "$MODEL" != "--model-only" ]; then
  # 코드(git이 관리하는 파일 + 아직 커밋 안 한 새 파일) + 녹음 + 평가용 실제 녹음 + 감정 등록 녹음
  # (한글·띄어쓰기 파일명도 그대로 다루도록 quotePath 끄고 한 줄씩 배열에 담음)
  FILES=()
  while IFS= read -r f; do FILES+=("$f"); done < <(
    { git -c core.quotePath=false ls-files; git -c core.quotePath=false ls-files --others --exclude-standard; } \
    | grep -v -E '^(out/|archive/|results.html|.*\.pdf$)' )
  EXTRA="voice_corpus eval_real profiles/이현서/clips"
  # Mac에서 만든 Gemini 결과가 있으면 같이 올림 → Pod 의 음성 변환(B 경로)이 바로 변환할 수 있게
  [ -d out/s2st/gemini_live ] && EXTRA="$EXTRA out/s2st/gemini_live"
  echo "[push] 코드 ${#FILES[@]}개 + $EXTRA"
  COPYFILE_DISABLE=1 tar --no-xattrs -cf - "${FILES[@]}" $EXTRA | "${SSH[@]}" \
    "cat > /root/push.tar && mkdir -p /workspace/myvoice && tar --no-same-owner -xf /root/push.tar -C /workspace/myvoice && rm -f /root/push.tar"
fi

if [ "$MODEL" = "--model" ] || [ "$MODEL" = "--model-only" ]; then
  F=models/ft_all.pth; MB=64
  N=$(( ( $(stat -f%z "$F") + MB*1048576 - 1 ) / (MB*1048576) ))
  echo "[push] $F (0.88GB) 를 ${MB}MB × ${N}조각, 8줄기 동시로 올리는 중…"
  "${SSH[@]}" "rm -rf /root/ft_parts && mkdir -p /root/ft_parts"
  export KEY PORT DEST F MB
  seq 0 $((N-1)) | xargs -P 8 -I{} bash -c \
    'dd if="$F" bs=1048576 skip=$(( {} * MB )) count=$MB 2>/dev/null | ssh -i "$KEY" -p "$PORT" -o ServerAliveInterval=30 "$DEST" "cat > /root/ft_parts/$(printf %03d {})" && echo "  조각 {} 완료"'
  WANT=$(shasum -a 256 "$F" | cut -d' ' -f1)
  "${SSH[@]}" "cd /root/ft_parts && mkdir -p /workspace/myvoice/models && cat \$(ls | sort) > /workspace/myvoice/models/ft_all.pth.part \
    && [ \"\$(sha256sum /workspace/myvoice/models/ft_all.pth.part | cut -d' ' -f1)\" = $WANT ] \
    && mv /workspace/myvoice/models/ft_all.pth.part /workspace/myvoice/models/ft_all.pth && rm -rf /root/ft_parts && echo '[push] 모델 확인(sha256) 완료'"
fi
echo "[push] 끝 → Pod: cd /workspace/myvoice && bash runpod/setup.sh"
