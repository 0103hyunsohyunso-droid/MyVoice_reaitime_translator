"""out/app_check/results.json (scripts/app_check.py 결과) → out/app_check/index.html (스크립트 없이 열리는 정적 페이지).
파이썬 기본 모듈만 씀 → Mac 에서 바로:  python3 scripts/app_check_page.py [out/app_check]
데모 점검 결과(out/demo_check/results.json)가 있으면 비슷한 높이의 목소리와 비교하는 표도 붙인다."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def grade(w: float):
    return ("good", "꽤 닮음") if w >= 90 else ("mid", "어느 정도") if w >= 84 else ("bad", "덜 닮음")


def gender(hz: float) -> str:
    return "여성" if hz >= 165 else "남성"


def build(root: Path) -> Path:
    res = json.loads((root / "results.json").read_text(encoding="utf-8"))
    names = sorted(res, key=natural)
    esc = html.escape
    rows, cards = [], []
    for n in names:
        r = res[n]
        cls, word = grade(r["after"]["wavlm"])
        g = f"{gender(r['pitch_hz'])} · {r['pitch_hz']} Hz"
        rows.append(f"<tr><td><a href='#{esc(n)}'>{esc(n)}</a></td><td>{g}</td><td>{r['enroll_s']}초</td>"
                    f"<td>{r['before']['wavlm']}</td><td><b>{r['after']['wavlm']}</b></td><td class='{cls}'>{word}</td>"
                    f"<td>{r.get('at', '')}</td></tr>")
        cards.append(f"""<div class="card" id="{esc(n)}"><h2>{esc(n)} <small>{g} · 등록 녹음 {r['enroll_s']}초</small></h2>
  <div class="row"><b>진짜 목소리 <small>(등록 녹음 중 평온)</small></b><audio controls preload="none" src="{esc(n)}/real.wav"></audio></div>
  <div class="row"><b>영어 · 맞추기 전</b><audio controls preload="none" src="{esc(n)}/before.wav"></audio><span class="sc">{r['before']['wavlm']}</span></div>
  <div class="row"><b>영어 · 맞춘 뒤 <small>(앱이 지금 쓰는 목소리)</small></b><audio controls preload="none" src="{esc(n)}/en.wav"></audio><span class="sc {cls}">{r['after']['wavlm']}</span></div>
  <p class="meta">닮은 정도 {r['before']['wavlm']} → <b>{r['after']['wavlm']}</b> <span class="{cls}">{word}</span> · 예시 소리 {r['ref_s']}초 (평온 녹음) · {esc(r.get('kind', ''))}</p></div>""")

    compare = ""
    demo_p = root.parent / "demo_check" / "results.json"
    if demo_p.exists():
        demo = json.loads(demo_p.read_text(encoding="utf-8"))
        drows = "".join(f"<tr><td>{esc(k)}</td><td>{gender(v['pitch_hz'])} · {v['pitch_hz']:.0f} Hz</td>"
                        f"<td>{v['before']['wavlm']}</td><td><b>{v['after']['wavlm']}</b></td></tr>"
                        for k, v in sorted(demo.items(), key=lambda kv: kv[1]["pitch_hz"]) if k.startswith("zeroth"))
        compare = f"""<h2>비교: <a href="../demo_check/index.html">데모 점검</a>의 한국어 목소리 (낮은 목소리부터)</h2>
<p class="note">데모 점검은 1분 녹음에 안 들어간 다른 녹음과 비교해서, 위 표보다 2점쯤 엄하게 채점돼요.</p>
<table><tr><th>사람</th><th>목소리</th><th>맞추기 전</th><th>맞춘 뒤</th></tr>{drows}</table>"""

    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>앱에서 만든 목소리 점검</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;max-width:820px;margin:24px auto;padding:0 16px;color:#222;line-height:1.55}}
h1{{font-size:22px}}.note{{color:#555;font-size:15px}}
table{{border-collapse:collapse;margin:12px 0;font-size:14px}}td,th{{border:1px solid #ddd;padding:5px 9px;text-align:left}}
.card{{border:1px solid #ddd;border-radius:14px;padding:14px 18px;margin:14px 0}}
h2{{font-size:17px;margin:18px 0 8px}}h2 small{{font-weight:400;color:#888;font-size:13px;margin-left:6px}}
.row{{display:flex;align-items:center;gap:12px;margin:8px 0;flex-wrap:wrap}}.row b{{width:230px;font-size:14px}}audio{{height:36px;flex:1;min-width:240px}}
.row b small{{font-weight:400;color:#888}}.sc{{font-size:13px;color:#666;width:36px;text-align:right}}
.meta{{color:#666;font-size:13px;margin:6px 0 0}}.good{{color:#0a7a3d;font-weight:600}}.mid{{color:#b26b00;font-weight:600}}.bad{{color:#c0392b;font-weight:600}}
</style></head><body>
<h1>앱에서 만든 목소리 점검 ({len(names)}명)</h1>
<p class="note">휴대폰 앱으로 녹음하고 맞춘 목소리를 <a href="../demo_check/index.html">데모 점검 페이지</a>와 <b>똑같은 영어 3문장</b>으로 바꿔 봤어요.
변환은 앱 서버와 같은 코드·같은 설정이에요 (맞춘 뒤 = 앱이 실제로 불러 쓰는 목소리).</p>
<p class="note"><b>닮은 정도</b>(WavLM, 100점 만점): 같은 사람 녹음끼리 약 97 · 남의 목소리 약 71~76.
앱 사용자는 녹음이 등록한 1분뿐이라 정답이 <b>등록 녹음 자체</b>예요 → 데모 점검보다 2점쯤 후해요.</p>
<table><tr><th>이름</th><th>목소리</th><th>녹음</th><th>맞추기 전</th><th>맞춘 뒤</th><th></th><th>잰 때</th></tr>{''.join(rows)}</table>
<div class="card"><h2>변환하기 전 Gemini 영어 <small>(여기에 목소리 색깔만 입혀요)</small></h2>
  <div class="row"><b>Gemini 원래 영어 3문장</b><audio controls preload="none" src="source.wav"></audio></div>
  <p class="meta">말 빠르기 · 억양 · 영어 발음은 이 소리를 따라가요. 목소리 높이는 약 220 Hz예요.</p></div>
{''.join(cards)}
{compare}
</body></html>"""
    out = root / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print("ok", build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out" / "app_check"))
