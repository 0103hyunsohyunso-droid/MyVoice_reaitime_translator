#!/usr/bin/env bash
# B 경로 실험: Gemini가 만든 영어 음성 → Seed-VC 음성 변환 → 내 목소리 (RunPod에서 실행)
#
# Seed-VC = 말(발음·속도·억양)은 그대로 두고 음색만 바꾸는 모델. 내 녹음으로 파인튜닝하면 더 '나'에 가까워진다.
#   - 학습: data/corpus/hyunseo/wavs 의 내 녹음 (평가용 T1_* 문장은 빼고) · 대본 필요 없음
#   - 변환: out/s2st/<원본 방식>/T1_00x.wav  →  out/s2st/b_<원본>_seedvc/T1_00x.wav
#   - 지연: 원본 방식의 지연 + 음성 변환 지연(실시간 모드 추정값 --vc_delay_ms) → 나중에 스트리밍으로 실측
#   - 라이선스: GPL-3.0, 저장소는 2025-11 보관(archived) 상태 → 연구·시연용
#
# 사용:  bash scripts/vc_seedvc.sh [원본 방식=gemini_live] [학습 스텝=1000] [변환 지연 추정 ms=300]
#        (먼저 python scripts/prep_corpus.py 로 data/corpus/hyunseo 를 만들어 둘 것)
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
SRC="${1:-gemini_live}"; STEPS="${2:-1000}"; VC_DELAY="${3:-300}"
SV="${SEEDVC_DIR:-/workspace/seed-vc}"
# 가상환경은 Pod 의 컨테이너 디스크(/root)에: 네트워크 볼륨에 torch 를 깔면 작은 파일 수만 개라 20분+ 걸림.
# (Pod 을 새로 만들면 다시 설치되지만 로컬 디스크라 몇 분이면 끝. 학습 결과 runs/ 는 $SV 에 그대로 남음)
VENV="${SEEDVC_VENV:-/root/seedvc_venv}"
RUN=myvoice_${STEPS}
CFG=configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml

# 1) 설치 (처음 한 번): 전용 가상환경 — 이 저장소는 torch 2.4 를 고정해서 우리 환경과 섞지 않는다
if [ ! -d "$SV" ]; then git clone -q https://github.com/Plachtaa/seed-vc "$SV"; fi
if [ ! -f "$VENV/bin/activate" ]; then
  echo "[1/4] Seed-VC 설치 (몇 분)"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
  grep -v -E -- '--pre|^torch|^--extra-index-url|^--index-url' "$SV/requirements.txt" > "$SV/req.txt"
  # 다른 패키지가 torch 를 최신(2.15)으로 몰래 올려 torchvision 0.19 와 어긋나는 걸 막기 위해 버전 고정(constraints)
  printf "torch==2.4.0\ntorchvision==0.19.0\ntorchaudio==2.4.0\n" > "$SV/constraints.txt"
  "$VENV/bin/pip" install -q -r "$SV/req.txt" -c "$SV/constraints.txt" --extra-index-url https://download.pytorch.org/whl/cu121
else
  echo "[1/4] Seed-VC 설치돼 있음"
fi
PY="$VENV/bin/python"

# 2) 학습 데이터: 내 녹음 (T1 평가 문장 제외)
DATA="$SV/data/myvoice"
if [ ! -d "$DATA" ]; then
  mkdir -p "$DATA"
  find "$ROOT/data/corpus/hyunseo/wavs" -name '*.wav' ! -name 'T1_*' -exec cp {} "$DATA/" \;
fi
echo "[2/4] 학습 데이터 $(ls "$DATA" | wc -l)개 (평가 문장 T1_* 제외)"

# 3) 파인튜닝
if [ ! -f "$SV/runs/$RUN/ft_model.pth" ]; then
  echo "[3/4] 파인튜닝 $STEPS 스텝"
  (cd "$SV" && "$PY" train.py --config "./$CFG" --dataset-dir "$DATA" --run-name "$RUN" \
      --batch-size 2 --max-steps "$STEPS" --max-epochs 1000 --save-every 500 --num-workers 0)
else
  echo "[3/4] 파인튜닝 결과 있음: $SV/runs/$RUN"
fi
CKPT="$SV/runs/$RUN/ft_model.pth"
RCFG="$(ls "$SV/runs/$RUN"/*.yml | head -1)"

# 4) 변환: 참조 = 끊김 없는 내 영어 녹음 1개
if ! ls "$ROOT/out/s2st/$SRC"/T1_*.wav >/dev/null 2>&1; then
  echo "[4/4] out/s2st/$SRC 에 변환할 음성이 아직 없어요 → 학습만 하고 끝 (나중에 다시 실행하면 변환)"
  exit 0
fi
REF="$(cd "$ROOT" && python -c "
from pipeline.corpus import corpus_dir, pick_refs, is_fluent
print(pick_refs(corpus_dir('hyunseo'), 6, langs=('en',), keep=is_fluent)[0])")"
OUT="$ROOT/out/s2st/b_${SRC}_seedvc"
mkdir -p "$OUT"
echo "[4/4] 변환: out/s2st/$SRC → $OUT (참조: $(basename "$REF"))"
for f in "$ROOT/out/s2st/$SRC"/T1_*.wav; do
  tmp="$(mktemp -d)"
  (cd "$SV" && "$PY" inference.py --source "$f" --target "$REF" --output "$tmp" \
      --diffusion-steps 25 --length-adjust 1.0 --inference-cfg-rate 0.7 \
      --f0-condition False --auto-f0-adjust False --semi-tone-shift 0 \
      --checkpoint "$CKPT" --config "$RCFG" --fp16 True > /dev/null)
  mv "$(ls "$tmp"/*.wav | head -1)" "$OUT/$(basename "$f")"
  rm -rf "$tmp"
done

# 지연 기록: 원본 방식 지연 + 음성 변환 지연(추정)
python - "$ROOT/out/s2st/$SRC/timings.json" "$OUT/timings.json" "$VC_DELAY" <<'EOF'
import json, sys
src, dst, d = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = json.load(open(src, encoding="utf-8"))
for v in t.values():
    for k in ("lag_end_ms", "lag_start_ms"):
        if v.get(k) is not None:
            v[k] += d
    v["vc"] = "seed-vc xlsr-tiny ft"; v["vc_delay_ms_estimate"] = d
json.dump(t, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
EOF
echo "끝: $OUT  →  python scripts/eval_s2st.py"
