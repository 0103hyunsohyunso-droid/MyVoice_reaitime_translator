#!/bin/zsh
# RunPod 키 넣기 도우미 — 더블클릭하면 터미널 창이 뜨고, 키를 붙여넣기만 하면 된다.
# 키는 이 창에서만 입력되고 화면·채팅·파일 어디에도 그대로 남지 않는다 (runpodctl 설정에만 저장).
clear
echo ""
echo "=========================================="
echo "   RunPod 키 넣기"
echo "=========================================="
echo ""
echo "  새로 만든 RunPod 키를 붙여넣고(⌘+V) Enter 를 누르세요."
echo "  (붙여넣어도 화면에 안 보이는 게 정상이에요)"
echo ""
while true; do
  read -s "K?  키: "
  echo ""
  [ -n "$K" ] && break
  echo "  아무것도 안 들어왔어요. 키를 붙여넣고(⌘+V) Enter 를 눌러 주세요."
done
echo ""
if true; then
  OUT=$(runpodctl doctor --api-key "$K" 2>&1)
  unset K
  if echo "$OUT" | python3 -c "
import sys, json, re
txt = sys.stdin.read()
m = re.search(r'\{.*\"checks\".*?\n\}', txt, re.S)
d = json.loads(m.group(0)) if m else {}
ok = {c['name']: c['status'] for c in d.get('checks', [])}
sys.exit(0 if ok.get('api_key') == 'pass' and ok.get('api_connectivity') == 'pass' else 1)
"; then
    echo "  ✅ 성공! RunPod 키가 저장됐어요."
    echo "     이제 Claude에게 '됐어'라고 말해 주세요."
  else
    echo "  ❌ 키가 맞지 않거나 권한이 부족해요. 아래 내용을 Claude에게 보여 주세요:"
    echo "$OUT" | grep -E '"(name|status|error)"' | sed 's/^/     /'
  fi
fi
echo ""
read -k1 "?  (아무 키나 누르면 창이 닫혀요)"
exit 0
