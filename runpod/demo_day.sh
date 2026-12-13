#!/usr/bin/env bash
# (Mac) 시연 날 한 번에: Pod 켜기 → 앱 서버 켜기(Gemini 키는 키체인에서 바로 넘김) → 점검 → 휴대폰 주소.
#
#   bash runpod/demo_day.sh start <pod-id>     멈춰 둔 Pod 켜기 (3번 시도). 안 켜지면 'new' 를 쓰라고 알려 줌
#   bash runpod/demo_day.sh new                새 Pod 만들기 (RTX 4090 · 시간당 $0.89, 같은 저장 공간 17imfkwt85 · 다른 GPU 는 MYVOICE_GPU)
#                                              ※ 돈이 드는 일이라 직접 실행할 때만 쓰세요
#   bash runpod/demo_day.sh check <pod-id>     켜져 있는 서버 점검만 (6개 언어 동시통역 연결까지)
#   bash runpod/demo_day.sh stop <pod-id>      시연 끝나면 끄기 (/root 는 지워지고 /workspace 는 남음)
#
# 서버를 켜기 전에 이 Mac 의 최신 코드(app · pipeline · runpod · scripts)를 올림.
# 점검하는 것: 앱 화면(/app/) · 목소리 변환 모델 · Gemini 키 · 목소리 목록 · 동시통역 연결(영어·중국어·일본어·스페인어·프랑스어·독일어)
# 12-07~08 경험: 멈춘 4090 Pod 은 '빈 GPU 없음'으로 자주 다시 안 켜짐 → 그럴 땐 new (데이터는 저장 공간에 있어서 그대로)
set -uo pipefail
cd "$(dirname "$0")/.."
CMD="${1:-}"; POD="${2:-}"
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
VOLUME=17imfkwt85
PROFILE="${MYVOICE_DEMO_PROFILE:-이현서}"     # 점검할 때 쓸 목소리 (맞추기 끝난 목소리여야 함)
# 12-11: EU-RO-1 에 4090 이 다 나가서 못 만듦 → 다른 GPU 로: MYVOICE_GPU="NVIDIA RTX PRO 4000 Blackwell" (24 GB · 시간당 $0.57)
#        그 데이터 센터에 지금 있는 GPU 보기: runpodctl datacenter list
GPU="${MYVOICE_GPU:-NVIDIA GeForce RTX 4090}"

say() { printf '\033[1m[시연]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[시연] %s\033[0m\n' "$*"; exit 1; }
field() { runpodctl pod get "$POD" 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print(eval('d' + sys.argv[1]))" "$1" 2>/dev/null; }

ssh_ready() {
  for _ in $(seq 1 30); do
    IP=$(field "['ssh']['ip']"); PORT=$(field "['ssh']['port']")
    if [ -n "$IP" ] && [ "$IP" != "None" ] && ssh -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -i "$KEY" -p "$PORT" "root@$IP" true 2>/dev/null; then
      say "ssh 연결됨: -p $PORT root@$IP"; return 0
    fi
    sleep 10
  done
  die "ssh 가 5분 안에 안 열렸어요. RunPod 웹에서 Pod 상태를 봐 주세요"
}

server_up() {
  local S=(ssh -o ConnectTimeout=20 -i "$KEY" -p "$PORT" "root@$IP")
  if "${S[@]}" 'pgrep -f "[u]vicorn app.server:app" >/dev/null'; then say "서버가 이미 켜져 있어요 (코드는 안 올림)"; return 0; fi
  # 이 Mac 의 최신 코드(app · pipeline · runpod · scripts, 커밋 안 한 것 포함, 약 1 MB)를 먼저 올림. 녹음·모델은 저장 공간에 이미 있음
  say "최신 코드 올리는 중"
  { git -c core.quotePath=false ls-files app pipeline runpod scripts; git -c core.quotePath=false ls-files --others --exclude-standard app pipeline runpod scripts; } \
    | sort -u | COPYFILE_DISABLE=1 tar cf - -T - | "${S[@]}" 'cd /workspace/myvoice && tar xf - --no-same-owner 2>/dev/null; true' \
    || die "코드 올리기 실패"
  security find-generic-password -s GEMINI_API_KEY -w >/dev/null 2>&1 || die "Mac 키체인에 GEMINI_API_KEY 가 없어요 (runpod/set_gemini_key.command)"
  say "서버 켜는 중 (큰 환경이라 2~4분)"
  # 키는 화면·파일에 남기지 않고 ssh 입력으로만 넘김
  security find-generic-password -s GEMINI_API_KEY -w | "${S[@]}" 'read -r GEMINI_API_KEY; export GEMINI_API_KEY; cd /workspace/myvoice && mkdir -p logs && (setsid nohup bash runpod/live_server.sh > logs/live_server.log 2>&1 < /dev/null &)'
  for i in $(seq 1 60); do
    if "${S[@]}" 'grep -q "startup complete" /workspace/myvoice/logs/live_server.log' 2>/dev/null; then say "서버 준비 끝 ($((i * 10))초쯤)"; return 0; fi
    if "${S[@]}" 'grep -qE "Traceback|Address already in use" /workspace/myvoice/logs/live_server.log' 2>/dev/null; then
      "${S[@]}" 'tail -20 /workspace/myvoice/logs/live_server.log'; die "서버가 켜지다 멈췄어요 (위 기록)"
    fi
    sleep 10
  done
  die "10분 안에 서버가 안 켜졌어요: ssh 로 들어가 logs/live_server.log 를 봐 주세요"
}

check() {
  local BASE="https://$POD-8000.proxy.runpod.net"
  local code; code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 "$BASE/app/")
  [ "$code" = 200 ] && say "앱 화면 OK" || die "앱 화면이 안 열려요 (HTTP $code)"
  curl -s --max-time 30 "$BASE/api/live/status" | python3 -c "
import json,sys; d=json.load(sys.stdin)
print('[시연] 목소리 변환 모델', 'OK' if d['vc_loaded'] else '아직 안 올라옴(첫 연결 때 올림)', '· Gemini 키', 'OK' if d['gemini_key'] else '없음 ✗')
sys.exit(0 if d['gemini_key'] else 1)" || die "서버에 Gemini 키가 없어요 → stop 하고 다시 start"
  curl -s --max-time 30 "$BASE/api/profiles" | python3 -c "
import json,sys; ps=json.load(sys.stdin); ps=ps.get('profiles', ps) if isinstance(ps, dict) else ps
names=[p['name'] if isinstance(p, dict) else p for p in ps]
print('[시연] 목소리', len(names), '개:', ', '.join(names[:12]) + (' …' if len(names) > 12 else ''))"
  for lang in en zh ja es fr de; do
    .venv/bin/python - "$BASE" "$PROFILE" "$lang" <<'PY' || die "동시통역 연결 실패 ($lang)"
import asyncio, json, sys, time, urllib.parse
import websockets
base, prof, lang = sys.argv[1:]
url = base.replace("https://", "wss://") + "/ws/live?" + urllib.parse.urlencode({"profile": prof, "lang": lang, "learn": "0"})
async def main():
    t = time.time()
    async with websockets.connect(url, max_size=None, open_timeout=60, ping_interval=None) as ws:
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 120))
            if m.get("type") == "ready":
                print(f"[시연] 동시통역 {dict(en='영어', zh='중국어', ja='일본어', es='스페인어', fr='프랑스어', de='독일어')[lang]} 연결 OK ({time.time() - t:.1f}초) · 목소리 {m.get('voice')} · 변환 {m.get('vc')}")
                return 0
            if m.get("type") == "error":
                print("[시연] 오류:", m.get("message")); return 1
sys.exit(asyncio.run(main()))
PY
  done
  say "휴대폰에서 열 주소:  $BASE/app/"
  say "끝나면 꼭:  bash runpod/demo_day.sh stop $POD   (켜 둔 동안 시간당 약 1,250원)"
}

case "$CMD" in
  start)
    [ -n "$POD" ] || die "Pod 이름이 필요해요: bash runpod/demo_day.sh start <pod-id>"
    if [ "$(field "['runtimeStatus']")" != running ]; then
      ok=0
      for t in 1 2 3; do
        say "Pod 켜는 중 ($t/3)"
        if runpodctl pod start "$POD" >/dev/null 2>&1; then ok=1; break; fi
        sleep 20
      done
      [ $ok = 1 ] || die "Pod 이 안 켜져요 (보통 그 컴퓨터에 빈 GPU 가 없어서). 새로 만들려면: bash runpod/demo_day.sh new"
    fi
    ssh_ready; server_up; check ;;
  new)
    say "새 Pod 만들기: $GPU · EU-RO-1 · 저장 공간 $VOLUME"
    read -r -p "[시연] 정말 만들까요? (y/N) " yn; [ "$yn" = y ] || die "취소했어요"
    out=$(runpodctl pod create --name "myvoice-demo-$(date +%m%d)" --gpu-id "$GPU" \
      --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 --container-disk-in-gb 50 \
      --ports "8888/http,8000/http,22/tcp" --env '{"COQUI_TOS_AGREED":"1"}' \
      --data-center-ids EU-RO-1 --network-volume-id "$VOLUME" --wait 2>&1) || { echo "$out" | tail -5; die "만들기 실패"; }
    POD=$(echo "$out" | grep -oE '"id": *"[a-z0-9]+"' | head -1 | sed -E 's/.*"([a-z0-9]+)"$/\1/')
    [ -n "$POD" ] || { echo "$out" | tail -5; die "새 Pod 이름을 못 읽었어요"; }
    say "새 Pod: $POD"
    ssh_ready; server_up; check ;;
  check)
    [ -n "$POD" ] || die "Pod 이름이 필요해요"
    check ;;
  stop)
    [ -n "$POD" ] || die "Pod 이름이 필요해요"
    runpodctl pod stop "$POD" >/dev/null && say "껐어요: $POD (저장 공간 /workspace 는 남음)" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
