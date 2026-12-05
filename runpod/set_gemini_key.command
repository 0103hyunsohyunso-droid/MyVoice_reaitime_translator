#!/bin/zsh
# Gemini 키 넣기 도우미 — 더블클릭하면 터미널 창이 뜨고, 키를 붙여넣기만 하면 된다.
# 키는 Mac 키체인(서비스 이름 GEMINI_API_KEY)에만 저장된다. 화면·채팅·파일에는 남지 않는다.
cd "$(dirname "$0")/.."
clear
echo ""
echo "=========================================="
echo "   Gemini 키 넣기"
echo "=========================================="
echo ""
echo "  AI Studio 에서 새로 만든 Gemini 키를 붙여넣고(⌘+V) Enter 를 누르세요."
echo "  (붙여넣어도 화면에 안 보이는 게 정상이에요)"
echo ""
while true; do
  read -s "G?  키: "
  echo ""
  [ -n "$G" ] && break
  echo "  아무것도 안 들어왔어요. 키를 붙여넣고(⌘+V) Enter 를 눌러 주세요."
done
security add-generic-password -U -a "$USER" -s GEMINI_API_KEY -w "$G"
unset G
echo ""
echo "  확인하는 중…"
.venv/bin/python - <<'EOF'
import subprocess
k = subprocess.run(["security", "find-generic-password", "-s", "GEMINI_API_KEY", "-w"],
                   capture_output=True, text=True).stdout.strip()
try:
    from google import genai
    client = genai.Client(api_key=k, http_options={"api_version": "v1beta"})   # Live 모델은 v1beta 에 있음
    client.models.get(model="gemini-4-live-translate")
    print("  ✅ 성공! Gemini 키가 저장됐고 Gemini 4 Live Translate 를 쓸 수 있어요.")
    print("     이제 Claude에게 '됐어'라고 말해 주세요.")
except Exception as e:
    msg = str(e).replace(k, "<키>") if k else str(e)
    print("  ❌ 키는 저장됐지만 확인에 실패했어요. 아래 내용을 Claude에게 보여 주세요:")
    print("    ", msg[:300])
EOF
echo ""
read -k1 "?  (아무 키나 누르면 창이 닫혀요)"
exit 0
