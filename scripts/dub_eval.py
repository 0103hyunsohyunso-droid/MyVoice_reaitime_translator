"""영상 더빙 채점 (12-08): scripts/drama_scene.py 로 만든 장면(정답 있음)을 pipeline/dub.run 으로 더빙하고 잰다.
  화자 나누기   맞힌 비율 = 한 사람만 말하는 구간에서 '그 사람'으로 붙인 시간 비율 (번호는 가장 잘 맞게 짝지음) · 찾은 사람 수
  닮은 정도     더빙된 목소리 vs 그 사람의 장면 밖 녹음(약 60초) — WavLM (같은 사람 약 97 · 남 71~76) · ECAPA
               비교: 원래 대사(나눈 뒤) · Gemini 가 낸 소리(바꾸기 전)
  자리 맞추기   빨리 말하게 한 문장 수 · 평균 배율 · 자리를 넘친 시간
  알아듣기      더빙 소리 받아쓰기(whisper)가 Gemini 통역 글과 다른 비율
  들어 보기     <out>/index.html (pipeline/dub_page: 영상 · 누가 언제 말했나 · 사람별 트랙 · 문장마다 소리)

  (Pod) python scripts/dub_eval.py --scene /root/work/dub_scenes/scene1_2p --out /root/work/dub/scene1_2p [--lang en] [--no-tune]
  Gemini 키는 환경변수 GEMINI_API_KEY (ssh 입력으로 넘김)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def edit_rate(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(1, len(ref))


def tokens(t, lang):
    if lang in ("zh", "ja"):
        return [c for c in t if "一" <= c <= "鿿" or "぀" <= c <= "ヿ"]
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", t.lower())


def diar_score(truth: list[dict], chunks: list[dict], end: float) -> dict:
    from scipy.optimize import linear_sum_assignment
    n = int(end * 100) + 1
    names = sorted({t["spk"] for t in truth})
    tl = np.full(n, -1)
    cnt = np.zeros(n, int)
    for t in truth:
        a, b = int(t["start"] * 100), int(t["end"] * 100)
        cnt[a:b] += 1
        tl[a:b] = names.index(t["spk"])
    tl[cnt > 1] = -2                                   # 겹친 곳은 채점 안 함
    pl = np.full(n, -1)
    for c in chunks:
        pl[int(c["start"] * 100): int(c["end"] * 100)] = c["spk"]
    np_ = max(pl.max() + 1, 1)
    M = np.zeros((np_, len(names)))
    for p in range(np_):
        for k in range(len(names)):
            M[p, k] = np.sum((pl == p) & (tl == k))
    r, c = linear_sum_assignment(-M)
    mapping = {int(p): names[k] for p, k in zip(r, c)}
    single = tl >= 0
    labeled = single & (pl >= 0)
    ok = sum(M[p, k] for p, k in zip(r, c))
    return {"acc": round(100 * ok / max(1, labeled.sum()), 1), "cover": round(100 * labeled.sum() / max(1, single.sum()), 1),
            "found": int(np_), "true": len(names), "map": mapping}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="이미 더빙한 결과(lines.json)로 채점만")
    ap.add_argument("--bank", help="배우 목록 이름 (pipeline/actor_bank) — 장면을 건너 같은 사람 알아보기 시험")
    a = ap.parse_args()
    from pipeline import dub
    from pipeline.speaker_verify import emb_ecapa, emb_wavlm
    scene, out = Path(a.scene), Path(a.out)
    truth = json.loads((scene / "truth.json").read_text())
    if a.reuse and (out / "lines.json").exists():
        res = json.loads((out / "lines.json").read_text())
    else:
        res = dub.run(scene / "scene.mp4", out, target=a.lang, tune=not a.no_tune, bank=a.bank, scene=scene.name)
    end = res["seconds"]
    d = diar_score(truth["turns"], res["chunks"], end)
    print(f"[eval] 화자 나누기: 맞힌 비율 {d['acc']}% · 대사로 잡은 비율 {d['cover']}% · 찾은 사람 {d['found']}명 (정답 {d['true']}명) · 짝 {d['map']}", flush=True)

    # 문장마다 정답 화자 (그 구간에서 가장 오래 말한 사람)
    def truth_of(L):
        ov = {}
        for t in truth["turns"]:
            o = min(L["end"], t["end"]) - max(L["start"], t["start"])
            if o > 0:
                ov[t["spk"]] = ov.get(t["spk"], 0) + o
        return max(ov, key=ov.get) if ov else None
    for i, L in enumerate(res["lines"]):
        L["truth"] = truth_of(L)

    def emb(y16):
        return {"wavlm": dub.unit(emb_wavlm(y16)), "ecapa": dub.unit(emb_ecapa(y16))}
    cents = {}
    for k, clips in truth["held"].items():
        ys, acc = [], 0.0
        for c in clips:
            y = librosa.load(ROOT / c, sr=16000)[0]
            ys.append(y)
            acc += len(y) / 16000
            if acc >= 60:
                break
        cents[k] = {j: dub.unit(np.mean([emb(y)[j] for y in ys], 0)) for j in ("wavlm", "ecapa")}

    sim = {}
    for kind, suf in (("dub", "_vc"), ("gemini", "_gem"), ("orig", "_src")):
        for k in cents:
            ys = []
            for i, L in enumerate(res["lines"]):
                f = out / "lines" / f"{i:03d}{suf}.wav"
                if L["truth"] == k and f.exists():
                    y, s = sf.read(f, dtype="float32")
                    ys.append(librosa.resample(y, orig_sr=s, target_sr=16000))
            if not ys:
                continue
            y = np.concatenate(ys)                    # 40초씩 나눠 재고 길이로 가중 평균 (긴 장면에서 GPU 메모리 넘침 방지)
            parts = [y[i:i + 40 * 16000] for i in range(0, len(y), 40 * 16000)]
            parts = [q for q in parts if len(q) >= 16000] or parts[:1]
            es = [emb(q) for q in parts]
            e = {j: dub.unit(sum(len(q) * x[j] for q, x in zip(parts, es))) for j in ("wavlm", "ecapa")}
            row = {}
            for j in ("wavlm", "ecapa"):
                same = float(e[j] @ cents[k][j]) * 100
                others = [float(e[j] @ cents[o][j]) * 100 for o in cents if o != k]
                row[j] = {"same": round(same, 1), "other": round(float(np.mean(others)), 1) if others else None,
                          "win": bool(not others or same > max(others))}
            sim.setdefault(kind, {})[k] = row
    for kind, rows in sim.items():
        print(f"[eval] 닮은 정도 {kind:6s}: " + " · ".join(
            f"{k} WavLM {r['wavlm']['same']} (남 {r['wavlm']['other']}) ECAPA {r['ecapa']['same']} (남 {r['ecapa']['other']})"
            for k, r in rows.items()), flush=True)

    errs = []
    for i, L in enumerate(res["lines"]):
        f = out / "lines" / f"{i:03d}_vc.wav"
        if f.exists() and L.get("tr"):
            y, s = sf.read(f, dtype="float32")
            segs, _ = dub.asr_model().transcribe(librosa.resample(y, orig_sr=s, target_sr=16000), language=a.lang, beam_size=1)
            hyp = ("" if a.lang in ("zh", "ja") else " ").join(x.text for x in segs)
            L["heard"] = hyp.strip()
            L["err"] = round(100 * edit_rate(tokens(L["tr"], a.lang), tokens(hyp, a.lang)), 1)
            errs.append(L["err"])
    leak = None
    if (out / "nonspeech.wav").exists():               # 더빙에 남긴 '말 밖의 목소리'에 한국어 말이 새어 들었나 (받아쓰기가 놓친 말)
        y, s_ = sf.read(out / "nonspeech.wav", dtype="float32")
        v, _ = sf.read(out / "vocals.wav", dtype="float32")
        y16 = librosa.resample(y.mean(1) if y.ndim == 2 else y, orig_sr=s_, target_sr=16000)
        segs, _ = dub.asr_model().transcribe(y16, language="ko", vad_filter=True, beam_size=1)
        txt = "".join(x.text for x in segs)
        hang = sum(1 for ch in txt if "가" <= ch <= "힣")
        total = sum(1 for L in res["lines"] for ch in L["text"] if "가" <= ch <= "힣")
        rel = 20 * np.log10((np.sqrt(np.mean(y ** 2)) + 1e-9) / (np.sqrt(np.mean(v ** 2)) + 1e-9))
        leak = {"syll": hang, "of": total, "pct": round(100 * hang / max(1, total), 1), "rel_db": round(float(rel), 1),
                "text": txt.strip()[:200]}
        print(f"[eval] 말 밖의 목소리: 대사보다 {leak['rel_db']} dB · 새어 든 한국어 {hang}음절 (전체 대사 {total}음절의 {leak['pct']}%)"
              f" {leak['text'][:80]}", flush=True)
    fast = [L["rate"] for L in res["lines"] if L.get("rate", 1) > 1.0]
    tim = {"lines": len(res["lines"]), "sped_up": len(fast), "mean_rate": round(float(np.mean(fast)), 2) if fast else 1.0,
           "over_s": round(sum(L.get("over_s", 0) for L in res["lines"]), 1),
           "missing": sum(1 for L in res["lines"] if not L.get("dub_s"))}
    print(f"[eval] 자리 맞추기: {tim} · 알아듣기 틀림 평균 {np.mean(errs) if errs else float('nan'):.1f}% · 걸린 시간 {res['times']}", flush=True)
    summary = {"diar": d, "sim": sim, "timing": tim, "err": round(float(np.mean(errs)), 1) if errs else None,
               "times": res["times"], "speakers": res["speakers"], "truth_speakers": truth["speakers"], "leak": leak}
    (out / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (out / "lines.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    from pipeline import dub_page
    print("[eval] 페이지:", dub_page.write(out), flush=True)


if __name__ == "__main__":
    main()
