"""영상 더빙 들어 보기 페이지 (12-08). 표준 라이브러리만 써서 Pod 에서도 Mac 에서도 다시 만들 수 있음.

  python -m pipeline.dub_page out/dub        # 결과 폴더마다 index.html + 모아 보기 out/dub/index.html

결과 폴더(lines.json 이 있는 곳) = pipeline/dub.run 의 out. 폴더 안 파일만 상대 경로로 가리켜서 폴더째 옮겨도 열림.
  · 정답(truth.json)이 <폴더>/../../dub_scenes/<이름>/ 에 있으면 '누가 언제 말했나'에 정답 줄과 틀린 곳을 같이 그림
  · eval.json(scripts/dub_eval.py 채점)이 있으면 점수 · 닮은 정도 · 찾은 사람 ↔ 정답 짝을 씀
  · 원래 영상: <폴더>/orig.mp4, 없으면 ../../dub_scenes/<이름>/scene.mp4
배우 목소리가 든 결과는 공개하지 않음 (이 페이지도 내 컴퓨터에서만 연다)."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

# 차트 색 (dataviz 기본 팔레트 1~8번, 순서 고정 · 검사 통과). 3:1 이 안 되는 색은 글자 이름표 · 표로 보완
LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
CRIT = "#dc3c3d"

SCENE_NAMES = {
    "scene1_2p": "장면 1 · 두 사람이 번갈아 말함",
    "scene2_3p": "장면 2 · 세 사람 (남자 둘 목소리가 비슷함)",
    "scene3_4p_fast": "장면 3 · 네 사람이 빠르게 주고받음 (말이 겹치는 곳 4번)",
    "scene4_6p_bits": "장면 4 · 여섯 명 (주연 둘 · 조연 둘 · 단역 둘) · 배경음악 크게 · 3분",
}

CSS = """
.viz-root{color-scheme:light;--surface:#fff;--plane:#f9f9f9;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
 --ring:rgba(11,11,11,.10);--good:#006c10;--crit:%(crit)s;%(light)s}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface:#191919;--plane:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;
 --grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);--good:#53c556;%(dark)s}}
body{margin:0;background:var(--plane);color:var(--ink);font-family:system-ui,-apple-system,"Apple SD Gothic Neo",sans-serif;line-height:1.55}
main{max-width:1280px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:24px;margin:8px 0 4px}h2{font-size:18px;margin:32px 0 8px}p.sub{color:var(--ink2);margin:0 0 12px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:16px;margin:12px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:12px 14px}
.tile .k{color:var(--ink2);font-size:13px}.tile .v{font-size:28px;font-weight:600;margin:2px 0}.tile .r{color:var(--ink2);font-size:12.5px}
.vids{display:grid;grid-template-columns:1fr 1fr;gap:12px}.vids video{width:100%%;border-radius:8px;background:#000}
.vids .lab{font-size:13px;color:var(--ink2);margin-bottom:4px}
table{border-collapse:collapse;width:100%%;font-size:14px}td,th{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:500;font-size:13px}td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
audio{width:200px;height:32px}.chip{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:baseline}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:4px 0 8px}
.legend span{display:inline-flex;align-items:center;gap:6px}
#tl{position:relative;user-select:none}#tl svg{display:block;width:100%%;cursor:pointer}
#tip{position:absolute;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--ring);border-radius:8px;
 box-shadow:0 4px 14px rgba(0,0,0,.12);padding:8px 10px;font-size:13px;max-width:360px;display:none;z-index:5}
#tip b{font-size:14px}#tip .s{color:var(--ink2)}
.small{font-size:12.5px;color:var(--ink2)}.bad{color:var(--crit)}a{color:var(--s0)}
"""


def _vars(cols, prefix="s"):
    return "".join(f"--{prefix}{i}:{c};" for i, c in enumerate(cols))


def _css():
    return CSS % {"crit": CRIT, "light": _vars(LIGHT), "dark": _vars(DARK)}


def _scene(d: Path) -> str | None:
    """결과 폴더 이름에 맞는 연습 장면 이름 (예: scene4_6p_bits_before → scene4_6p_bits, 가장 긴 것)."""
    base = d.parent.parent / "dub_scenes"
    names = [p.name for p in base.iterdir() if p.is_dir() and d.name.startswith(p.name)] if base.exists() else []
    return max(names, key=len) if names else None


def _title(d: Path) -> str:
    sc = _scene(d)
    if sc and sc in SCENE_NAMES:
        extra = d.name[len(sc):].strip("_")
        return SCENE_NAMES[sc] + (f" ({VARIANTS.get(extra, extra)})" if extra else "")
    return d.name


VARIANTS = {"before": "바꾸기 전 — 비교용"}


def _load(d: Path):
    res = json.loads((d / "lines.json").read_text())
    ev = json.loads((d / "eval.json").read_text()) if (d / "eval.json").exists() else None
    sc = _scene(d)
    tf = d.parent.parent / "dub_scenes" / sc / "truth.json" if sc else None
    truth = json.loads(tf.read_text()) if tf and tf.exists() else None
    return res, ev, truth


def _orig_video(d: Path) -> str | None:
    if (d / "orig.mp4").exists():
        return "orig.mp4"
    sc = _scene(d)
    if sc and (d.parent.parent / "dub_scenes" / sc / "scene.mp4").exists():
        return f"../../dub_scenes/{sc}/scene.mp4"
    return None


def _rows(res, ev, truth):
    """'누가 언제 말했나' 줄: 정답 사람마다 한 줄(+ 정답에 없는 찾은 사람). 찾은 번호 → 정답 이름 짝은 eval.json."""
    mp = {int(k): v for k, v in (ev or {}).get("diar", {}).get("map", {}).items()}
    found = sorted({c["spk"] for c in res["chunks"]})
    rows = []
    if truth:
        names = sorted(truth["speakers"])
        for i, n in enumerate(names):
            ss = [s for s in found if mp.get(s) == n]
            rows.append({"key": n, "label": n, "sub": ("찾은 사람 " + ", ".join(map(str, ss))) if ss else "못 찾음",
                         "col": i, "spk": ss, "truth": [[t["start"], t["end"]] for t in truth["turns"] if t["spk"] == n]})
        extra = [s for s in found if s not in mp]
        for j, s in enumerate(extra):
            rows.append({"key": f"x{s}", "label": f"사람 {s}", "sub": "정답에 없는 사람", "col": len(names) + j, "spk": [s], "truth": None})
    else:
        for s in found:
            rows.append({"key": str(s), "label": f"사람 {s}", "sub": "", "col": s, "spk": [s], "truth": None})
    for r in rows:
        r["found"] = [[c["start"], c["end"], c["text"]] for c in res["chunks"] if c["spk"] in r["spk"]]
        r["dub"] = [[L["dub_at"], L["dub_at"] + L["dub_s"], L.get("tr", ""), L.get("rate", 1)]
                    for L in res["lines"] if L["spk"] in r["spk"] and L.get("dub_s")]
    return rows, mp


def _wrong(res, truth, mp, step=0.02):
    """정답이 한 사람만 말하는 곳에서, 찾은 사람(짝지은 이름)이 다른 곳 → [시작, 끝] (0.1초 이상)."""
    if not truth:
        return []
    n = int(res["seconds"] / step) + 2
    tl = [None] * n
    cnt = [0] * n
    for t in truth["turns"]:
        for k in range(int(t["start"] / step), min(n, int(t["end"] / step))):
            cnt[k] += 1
            tl[k] = t["spk"]
    pl = [None] * n
    for c in res["chunks"]:
        for k in range(int(c["start"] / step), min(n, int(c["end"] / step))):
            pl[k] = mp.get(c["spk"], f"x{c['spk']}")
    spans, a = [], None
    for k in range(n):
        bad = cnt[k] == 1 and pl[k] is not None and pl[k] != tl[k]
        if bad and a is None:
            a = k
        if not bad and a is not None:
            if (k - a) * step >= 0.1:
                spans.append([round(a * step, 2), round(k * step, 2)])
            a = None
    return spans


def _au(d: Path, rel: str) -> str:
    return f"<audio controls preload='none' src='{html.escape(rel)}'></audio>" if (d / rel).exists() else "<span class='small'>—</span>"


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else None


def summary(d: Path) -> dict:
    """모아 보기용 숫자 몇 개."""
    res, ev, truth = _load(d)
    dub = (ev or {}).get("sim", {}).get("dub", {})
    return {"name": d.name, "title": _title(d), "seconds": res["seconds"], "target": res["target"],
            "acc": (ev or {}).get("diar", {}).get("acc"), "found": len({c["spk"] for c in res["chunks"]}),
            "true": len(truth["speakers"]) if truth else None,
            "wavlm": _avg([r["wavlm"]["same"] for r in dub.values()]),
            "wavlm_other": _avg([r["wavlm"]["other"] for r in dub.values()]),
            "lines": len(res["lines"]), "sped_up": (ev or {}).get("timing", {}).get("sped_up"),
            "over_s": (ev or {}).get("timing", {}).get("over_s"), "err": (ev or {}).get("err"),
            "total_s": res["times"].get("total"), "emb": res.get("diar", {}).get("emb", "ecapa")}


LANG_KO = {"en": "영어", "zh": "중국어", "ja": "일본어", "es": "스페인어", "fr": "프랑스어", "de": "독일어"}


def write(d: Path) -> Path:
    d = Path(d)
    res, ev, truth = _load(d)
    rows, mp = _rows(res, ev, truth)
    wrong = _wrong(res, truth, mp)
    sm = summary(d)
    lang = LANG_KO.get(res["target"], res["target"])
    title = _title(d)
    col_of = {}
    for r in rows:
        for s in r["spk"]:
            col_of[s] = r["col"]
    name_of = {s: mp.get(s) for s in col_of}

    # ---- 한눈에
    tiles = []
    if sm["acc"] is not None:
        tiles.append(("화자 나누기 맞힌 비율", f"{sm['acc']}%",
                      f"찾은 사람 {sm['found']}명 · 정답 {sm['true']}명. 100%면 모든 말에 맞는 사람을 붙임"))
    else:
        tiles.append(("찾은 사람", f"{sm['found']}명", "말한 시간이 4초보다 짧은 사람은 가장 비슷한 사람과 합침"))
    if sm["wavlm"] is not None:
        tiles.append(("더빙 목소리가 그 사람과 닮은 정도", f"{sm['wavlm']}",
                      f"WavLM 100점 기준 · 앱 평균 93 · 같은 사람 약 97 · 다른 사람 71~76. 이 장면의 다른 사람과는 {sm['wavlm_other']}"))
    if sm["sped_up"] is not None:
        tiles.append(("원래 대사 자리에 맞추기", f"{sm['sped_up']}/{sm['lines']}문장 빠르게",
                      f"최대 1.25배까지 빠르게 · 그래도 넘친 시간 합 {sm['over_s']}초"))
    if sm["err"] is not None:
        tiles.append(("더빙 말을 알아듣기", f"틀림 {sm['err']}%",
                      "더빙 소리를 받아 적은 글이 통역 글과 다른 비율 (사람 귀로 듣는 것보다 엄격함)"))
    lk = (ev or {}).get("leak")
    if lk:
        tiles.append(("통역 안 되고 남은 한국어", f"{lk['pct']}%",
                      f"더빙에 남긴 '말 밖의 목소리'(웃음 · 숨)에 섞여 들린 한국어: 전체 대사 {lk['of']}음절 중 {lk['syll']}음절"))
    if res.get("retranslated"):
        tiles.append(("다시 통역한 문장", f"{res['retranslated']}개",
                      "최대로 빨라도 자리를 넘칠 문장을 낱말 수를 정해 다시 통역해서 더 짧아진 수"))
    tiles.append(("걸린 시간", f"{round(sm['total_s'] or 0)}초", f"영상 {round(res['seconds'])}초 · 목소리 맞추기가 가장 오래 걸림"))
    tiles_html = "".join(f"<div class='tile'><div class='k'>{html.escape(k)}</div><div class='v'>{html.escape(v)}</div>"
                         f"<div class='r'>{html.escape(r)}</div></div>" for k, v, r in tiles)

    # ---- 영상
    ov = _orig_video(d)
    vids = (f"<div><div class='lab'>원래 영상</div><video id='v0' controls preload='metadata' src='{ov}'></video></div>" if ov else "") + \
        f"<div><div class='lab'>{lang} 더빙 (대사만 바꾸고 배경음은 그대로)</div><video id='v1' controls preload='metadata' src='dubbed.mp4'>" + \
        "".join(f"<track kind='subtitles' src='{f}' srclang='{c}' label='{lab}'{' default' if c != 'ko' else ''}>"
                for f, c, lab in ((f"subs_{res['target']}.vtt", res["target"], f"{lang} 자막"), ("subs_ko.vtt", "ko", "한국어 받아쓰기"))
                if (d / f).exists()) + "</video></div>"

    # ---- 사람별
    sim = (ev or {}).get("sim", {})
    spk_rows = []
    for r in rows:
        for s in r["spk"] or [None]:
            info = res["speakers"].get(str(s), {}) if s is not None else {}
            nm = r["label"]
            sd = sim.get("dub", {}).get(nm, {}).get("wavlm") if truth else None
            so = sim.get("orig", {}).get(nm, {}).get("wavlm") if truth else None
            simtxt = (f"<b>{sd['same']}</b> <span class='small'>(다른 사람과 {sd['other']})</span>" if sd else "—") + \
                (f"<br><span class='small'>원래 대사는 {so['same']}</span>" if so else "")
            chip = f"<span class='chip' style='background:var(--s{r['col'] % 8})'></span>"
            if s is None:
                spk_rows.append(f"<tr><td>{chip}<b>{html.escape(nm)}</b><br><span class='small'>못 찾음</span></td>"
                                "<td colspan=6 class='small'>이 사람의 말을 다른 사람에게 붙임</td></tr>")
                continue
            spk_rows.append(
                f"<tr><td>{chip}<b>{html.escape(nm)}</b><br><span class='small'>{html.escape(r['sub'])}</span></td>"
                f"<td class='num'>{info.get('talk_s', '—')}초</td>"
                f"<td>{_au(d, f'speakers/spk{s}_track.wav')}</td>"
                f"<td>{_au(d, f'speakers/spk{s}_ref.wav')}<br><span class='small'>{info.get('ref_s', '—')}초 · "
                f"{'참조 맞추기 함' if info.get('tuned') else '짧아서 맞추기 안 함'}</span></td>"
                f"<td>{_au(d, f'speakers/spk{s}_dub.wav')}</td><td class='num'>{simtxt}</td></tr>")

    # ---- 닮은 정도 표
    sim_html = ""
    if sim and truth:
        kinds = [("orig", "원래 대사 (장면에서 떼어 낸 것)"), ("gemini", "Gemini 통역 소리 (목소리 바꾸기 전)"), ("dub", "더빙 (그 사람 목소리로 바꾼 것)")]
        names = sorted(truth["speakers"])
        head = "".join(f"<th>{n}</th>" for n in names)
        body = ""
        for k, lab in kinds:
            cells = ""
            for n in names:
                c = sim.get(k, {}).get(n)
                cells += (f"<td class='num'><b>{c['wavlm']['same']}</b> <span class='small'>(남 {c['wavlm']['other']})</span></td>"
                          if c else "<td>—</td>")
            body += f"<tr><td>{lab}</td>{cells}</tr>"
        sim_html = (f"<h2>목소리 닮은 정도</h2><div class='card'><p class='small'>그 사람의 <b>장면에 안 쓴 다른 녹음 약 60초</b>와 비교한 WavLM 점수 "
                    "(100점 기준: 같은 사람 약 97 · 다른 사람 71~76 · 앱 평균 93). 괄호 = 이 장면의 다른 사람들 녹음과 비교 (낮을수록 잘 구별됨)</p>"
                    f"<table><tr><th></th>{head}</tr>{body}</table></div>")

    # ---- 문장마다
    line_rows = []
    for i, L in enumerate(res["lines"]):
        s = L["spk"]
        chip = f"<span class='chip' style='background:var(--s{col_of.get(s, s) % 8})'></span>"
        who = f"{chip}사람 {s}" + (f" → {name_of.get(s)}" if name_of.get(s) else "")
        if L.get("truth") and name_of.get(s) and L["truth"] != name_of.get(s):
            who += f"<br><span class='bad'>✕ 정답 {html.escape(L['truth'])}</span>"
        fit = f"{L.get('rate', 1)}배" + (f"<br><span class='small'>넘침 {L['over_s']}초</span>" if L.get("over_s") else "")
        line_rows.append(
            f"<tr><td class='num'><a href='#' data-t='{L['start']}'>{L['start']:.1f}초</a></td><td>{who}</td>"
            f"<td>{html.escape(L['text'])}</td><td>{html.escape(L.get('tr', ''))}"
            + (f"<br><span class='small'>처음 통역(자리에 안 들어가 다시): {html.escape(L['tr_long'])}</span>" if L.get("tr_long") else "")
            + (f"<br><span class='small'>들린 말: {html.escape(L['heard'])}</span>" if L.get("heard") else "")
            + f"</td><td>{_au(d, f'lines/{i:03d}_src.wav')}</td><td>{_au(d, f'lines/{i:03d}_gem.wav')}</td>"
            f"<td>{_au(d, f'lines/{i:03d}_vc.wav')}</td><td class='num'>{fit}</td></tr>")

    data = {"seconds": res["seconds"], "rows": rows, "wrong": wrong, "hasTruth": bool(truth)}
    emb = {"ecapa+wespeaker": "ECAPA + WeSpeaker 목소리 특징", "ecapa": "ECAPA 목소리 특징"}.get(sm["emb"], sm["emb"])
    doc = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} — {lang} 더빙</title><style>{_css()}</style>
<body class="viz-root"><main>
<p class="small"><a href="../index.html">← 모아 보기</a></p>
<h1>{html.escape(title)} → {lang} 더빙</h1>
<p class="sub">{'공개 한국어 음성(Zeroth, CC BY 4.0)으로 만든 연습 장면 · 배경음악은 코드로 만듦 · 정답(누가 언제 말했는지)을 알아서 채점할 수 있음' if truth else '넣은 영상'}</p>
<div class="tiles">{tiles_html}</div>
<h2>보고 듣기</h2><div class="card vids">{vids}</div>
<h2>누가 언제 말했나</h2>
<div class="card">
<div class="legend"><span><svg width="22" height="10"><rect x="1" y="1" width="20" height="8" rx="3" fill="none" stroke="var(--ink2)" stroke-width="1.5"/></svg>정답 (실제로 말한 곳)</span>
<span><svg width="22" height="10"><rect width="22" height="10" rx="3" fill="var(--ink2)"/></svg>찾음 (프로그램이 이 사람이라고 한 곳)</span>
<span><svg width="22" height="10"><rect width="22" height="10" rx="3" fill="var(--ink2)" opacity=".4"/></svg>더빙 소리가 나오는 곳</span>
{'<span><svg width="22" height="10"><rect width="22" height="10" rx="3" fill="var(--crit)"/></svg>✕ 틀린 곳</span>' if truth else ''}</div>
<div id="tl"><svg id="tls"></svg><div id="tip"></div></div>
<p class="small">막대에 마우스를 올리면 그때 한 말이 나오고, 누르면 위 두 영상이 그 시각으로 갑니다. 세로줄 = 지금 재생 위치.
나누는 방법: 말소리를 1.5초 창으로 훑어 창마다 {emb}을 재고, 비슷한 창끼리 묶음 (기준 {res.get('diar', {}).get('th', '—')}).
{f'틀린 곳 합 {round(sum(b - a for a, b in wrong), 1)}초.' if truth else ''}</p>
</div>
<h2>사람별로 듣기</h2>
<div class="card"><table><tr><th>사람</th><th>말한 시간</th><th>원래 대사만<br><span class="small">(영상 길이 그대로, 이 사람이 말한 곳만 남김)</span></th>
<th>목소리 참조<br><span class="small">(더빙 목소리를 만들 때 쓴 이 사람 말)</span></th><th>더빙만<br><span class="small">(이 사람 몫)</span></th><th>닮은 정도 (WavLM)</th></tr>
{''.join(spk_rows)}</table>
<p class="small">두 사람이 겹쳐 말한 곳은 '원래 대사만'에서 둘 다 들립니다 (대사를 사람별로 떼어 내지는 않음).</p></div>
<h2>소리 나눈 것</h2>
<div class="card"><table><tr><th>원래 소리</th><th>대사만 (Demucs 로 떼어 냄)</th><th>배경만 (음악 · 효과음)</th><th>말 밖의 목소리<br><span class="small">(웃음 · 숨 · 울음 — 더빙에 그대로 남김)</span></th><th>더빙 대사만</th></tr>
<tr><td>{_au(d, 'orig.wav')}</td><td>{_au(d, 'vocals.wav')}</td><td>{_au(d, 'rest.wav')}</td><td>{_au(d, 'nonspeech.wav')}</td><td>{_au(d, 'dub_voice.wav')}</td></tr></table>
<p class="small">더빙 영상에는 자막 두 개(통역 · 한국어 받아쓰기)가 들어 있어요. 영상 오른쪽 아래 ⋮ 또는 자막 버튼으로 켜고 끌 수 있어요.</p></div>
{sim_html}
<h2>문장마다</h2>
<div class="card"><table><tr><th>시각</th><th>사람</th><th>한국어 (받아쓰기)</th><th>{lang} 통역</th><th>원래</th><th>Gemini</th><th>더빙</th><th>빠르기</th></tr>
{''.join(line_rows)}</table></div>
</main>
<script type="application/json" id="data">{json.dumps(data, ensure_ascii=False).replace("</", "<\\/")}</script>
<script>{JS}</script></body></html>"""
    (d / "index.html").write_text(doc)
    return d / "index.html"


JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const svg = document.getElementById('tls'), tip = document.getElementById('tip'), box = document.getElementById('tl');
const vids = [document.getElementById('v0'), document.getElementById('v1')].filter(Boolean);
const NS = 'http://www.w3.org/2000/svg', LW = 150, RH = 46, AX = 26;
let X = null, head = null;
function el(n, a, p) { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); (p || svg).appendChild(e); return e; }
function txt(s, a, p) { const e = el('text', a, p); e.textContent = s; return e; }
function fmt(t) { return t.toFixed(1) + '초'; }
function showTip(ev, lines) {
  tip.replaceChildren();
  lines.forEach(([cls, s], i) => { const e = document.createElement(i ? 'div' : 'b'); if (cls) e.className = cls; e.textContent = s; tip.appendChild(e); });
  tip.style.display = 'block';
  const r = box.getBoundingClientRect(); let x = ev.clientX - r.left + 14, y = ev.clientY - r.top + 14;
  if (x + tip.offsetWidth > r.width) x = ev.clientX - r.left - tip.offsetWidth - 14;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}
function bar(a, b, y, h, attrs, tipLines) {
  const w = Math.max(2, X(b) - X(a) - 2);
  const r = el('rect', Object.assign({ x: X(a) + 1, y, width: w, height: h, rx: Math.min(3, h / 2) }, attrs));
  const hit = el('rect', { x: X(a), y: y - 3, width: w + 2, height: h + 6, fill: 'transparent' });
  hit.addEventListener('pointermove', (e) => { r.setAttribute('stroke', 'var(--ink)'); showTip(e, tipLines); });
  hit.addEventListener('pointerleave', () => { r.removeAttribute('stroke'); if (attrs.stroke) r.setAttribute('stroke', attrs.stroke); tip.style.display = 'none'; });
}
function draw() {
  svg.replaceChildren();
  const W = box.clientWidth, PW = W - LW - 12, rows = D.rows.length + (D.hasTruth ? 1 : 0), H = rows * RH + AX + 4;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H);
  X = (t) => LW + t / D.seconds * PW;
  const step = D.seconds > 120 ? 20 : D.seconds > 50 ? 10 : 5;
  for (let t = 0; t <= D.seconds + 1e-6; t += step) {
    el('line', { x1: X(t), x2: X(t), y1: 0, y2: rows * RH, stroke: 'var(--grid)', 'stroke-width': 1 });
    txt(t + '초', { x: X(t), y: rows * RH + 16, 'text-anchor': 'middle', 'font-size': 11.5, fill: 'var(--ink2)' });
  }
  el('line', { x1: LW, x2: LW + PW, y1: rows * RH, y2: rows * RH, stroke: 'var(--axis)' });
  D.rows.forEach((r, i) => {
    const y0 = i * RH, c = `var(--s${r.col % 8})`;
    txt(r.label, { x: 0, y: y0 + 20, 'font-size': 15, 'font-weight': 600, fill: 'var(--ink)' });
    txt(r.sub, { x: 0, y: y0 + 37, 'font-size': 11, fill: 'var(--ink2)' });
    const subs = r.truth ? [['정답', 5], ['찾음', 17], ['더빙', 31]] : [['찾음', 12], ['더빙', 28]];
    subs.forEach(([s, y]) => txt(s, { x: LW - 8, y: y0 + y + 8, 'text-anchor': 'end', 'font-size': 10.5, fill: 'var(--ink2)' }));
    let k = 0;
    if (r.truth) { r.truth.forEach(([a, b]) => bar(a, b, y0 + subs[0][1], 9, { fill: c, 'fill-opacity': .14, stroke: c, 'stroke-width': 1.5 }, [['', `정답 ${r.label}`], ['s', `${fmt(a)} – ${fmt(b)}`]])); k = 1; }
    r.found.forEach(([a, b, t]) => bar(a, b, y0 + subs[k][1], 11, { fill: c }, [['', t], ['s', `찾음 · ${r.sub || r.label} · ${fmt(a)} – ${fmt(b)}`]]));
    r.dub.forEach(([a, b, t, rate]) => bar(a, b, y0 + subs[k + 1][1], 9, { fill: c, 'fill-opacity': .4 }, [['', t || '(통역 없음)'], ['s', `더빙 · ${fmt(a)} – ${fmt(b)}` + (rate > 1 ? ` · ${rate}배 빠르게` : '')]]));
  });
  if (D.hasTruth) {
    const y0 = D.rows.length * RH;
    txt('✕ 틀린 곳', { x: 0, y: y0 + 22, 'font-size': 13, 'font-weight': 600, fill: 'var(--crit)' });
    txt(D.wrong.length ? '' : '없음', { x: LW + 4, y: y0 + 22, 'font-size': 12, fill: 'var(--ink2)' });
    D.wrong.forEach(([a, b]) => bar(a, b, y0 + 12, 12, { fill: 'var(--crit)' }, [['', '틀린 곳'], ['s', `${fmt(a)} – ${fmt(b)} · 정답과 다른 사람으로 붙임`]]));
  }
  head = el('line', { x1: LW, x2: LW, y1: 0, y2: rows * RH, stroke: 'var(--ink)', 'stroke-width': 1.5, opacity: .7 });
  svg.onclick = (e) => {
    const r = svg.getBoundingClientRect(), t = (e.clientX - r.left - LW) / PW * D.seconds;
    if (t >= 0 && t <= D.seconds) seek(t);
  };
  move();
}
function seek(t) { vids.forEach((v) => { v.currentTime = t; }); move(t); }
function move(t) {
  if (!head) return;
  if (t === undefined) { const p = vids.find((v) => !v.paused) || vids[vids.length - 1]; t = p ? p.currentTime : 0; }
  head.setAttribute('x1', X(t)); head.setAttribute('x2', X(t));
}
function loop() { if (vids.some((v) => !v.paused)) move(); requestAnimationFrame(loop); }
vids.forEach((v) => v.addEventListener('seeked', () => move()));
document.querySelectorAll('a[data-t]').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); seek(+a.dataset.t); box.scrollIntoView({ behavior: 'smooth', block: 'center' }); }));
new ResizeObserver(draw).observe(box); draw(); loop();
"""


def index(root: Path) -> Path:
    """모아 보기: root 아래 결과 폴더마다 카드 + (있으면) 화자 나누기 방식 비교 표 diar_compare.json."""
    root = Path(root)
    ds = sorted(p.parent for p in root.glob("*/lines.json"))
    cards = []
    for d in ds:
        write(d)
        s = summary(d)
        bits = []
        if s["acc"] is not None:
            bits.append(f"화자 나누기 <b>{s['acc']}%</b> 맞힘 · 찾은 사람 {s['found']}명 (정답 {s['true']}명)")
        else:
            bits.append(f"찾은 사람 {s['found']}명")
        if s["wavlm"] is not None:
            bits.append(f"더빙 목소리 닮은 정도 <b>{s['wavlm']}</b> (다른 사람과 {s['wavlm_other']})")
        if s["sped_up"] is not None:
            bits.append(f"{s['lines']}문장 중 {s['sped_up']}개 빠르게 · 넘친 시간 {s['over_s']}초")
        bits.append(f"영상 {round(s['seconds'])}초 → 만드는 데 {round(s['total_s'] or 0)}초")
        cards.append(f"<div class='tile'><div class='v' style='font-size:18px'><a href='{d.name}/index.html'>{html.escape(s['title'])}</a></div>"
                     f"<div class='k'>{LANG_KO.get(s['target'], s['target'])} 더빙</div><div class='r' style='font-size:14px;color:var(--ink)'>"
                     + "<br>".join(bits) + "</div></div>")
    comp = ""
    cf = root / "diar_compare.json"
    if cf.exists():
        c = json.loads(cf.read_text())
        ths = c["thresholds"]
        head = "".join(f"<th>기준 {t}</th>" for t in ths)
        body = ""
        for r in c["rows"]:
            cells = "".join(f"<td class='num'>{v[0]}% · {v[1]}/3</td>" if v else "<td>—</td>" for v in r["by_th"])
            body += f"<tr><td>{'<b>' if r.get('chosen') else ''}{html.escape(r['name'])}{'</b> ← 고름' if r.get('chosen') else ''}" \
                    f"<br><span class='small'>{html.escape(r['note'])}</span></td>{cells}</tr>"
        comp = (f"<h2>화자 나누기 방식 비교</h2><div class='card'><p class='small'>{html.escape(c['how'])}</p>"
                f"<table><tr><th>목소리 특징 모델</th>{head}</tr>{body}</table><p class='small'>{html.escape(c['note'])}</p></div>")
    doc = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>영상 더빙 결과 모아 보기</title><style>{_css()}</style><body class="viz-root"><main>
<h1>영상 더빙 결과 모아 보기</h1>
<p class="sub">한국어 장면 → 나오는 사람마다 <b>그 사람 목소리 그대로</b> 다른 언어로. 배경음악은 그대로 두고 대사만 바꿈.<br>
연습 장면은 공개 한국어 음성(Zeroth, CC BY 4.0)을 이어 붙여 만들어서 정답(누가 언제 말했는지)을 알고 채점할 수 있음.
닮은 정도(WavLM, 100점 기준): 같은 사람 약 97 · 다른 사람 71~76 · 지금 앱 평균 93.</p>
<div class="tiles">{''.join(cards)}</div>
{comp}
<h2>순서</h2><div class="card"><ol style="margin:0;padding-left:20px">
<li>대사 / 배경 나누기 (Demucs) — 배경음악 · 효과음은 마지막에 그대로 다시 깔기</li>
<li>받아쓰기 (whisper) — 낱말마다 시각</li>
<li>화자 나누기 — 1.5초 창마다 목소리 특징 → 비슷한 것끼리 묶기 → 낱말마다 투표 · 사람별 대사 트랙</li>
<li>사람마다 목소리 참조 만들고 맞추기 (앱과 같은 방법)</li>
<li>문장마다 Gemini 통역 (짧게 말하라고 지시) → 그 사람 목소리로 바꾸기 (Seed-VC)</li>
<li>원래 대사 자리에 맞추기 (긴 쉼 줄이기 → 최대 1.25배 빠르게 → 다음 대사를 1초까지 미루기) → 섞어서 영상에 붙이기</li>
</ol></div>
</main></body></html>"""
    (root / "index.html").write_text(doc)
    return root / "index.html"


if __name__ == "__main__":
    for a in sys.argv[1:] or ["out/dub"]:
        p = Path(a)
        print(index(p) if not (p / "lines.json").exists() else write(p))
