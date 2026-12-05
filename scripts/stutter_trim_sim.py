"""Gemini 영어 소리에서 문장 첫머리 '헛시작'(Proud.→Problem., Next.→Next week.)을 실시간으로 잘라 내는 시험 (Pod, Whisper).

  PYTHONPATH=/workspace/myvoice python scripts/stutter_trim_sim.py /root/gem_tmp/gem_kore_b1 ... --out /root/gem_tmp/trim

실시간으로 할 수 있는 것만 쓴다. 아직 오지 않은 소리를 봐야 하는 판단은 '기다린 만큼 늦게 내보냄'으로 계산한다.
  1. 소리 크기로 '말 덩어리'(섬)를 나눈다 (20ms 단위, 60ms 넘게 조용하면 끊긴 것으로 봄).
  2. 0.6초 이하 짧은 섬만 의심하고, 판단이 끝날 때까지 붙잡아 둔다.
     - 0.15초 미만이고 앞뒤로 떨어져 있음 → 딸깍 소리로 보고 버림
     - Whisper 로 들으니 um/uh/a 같은 군소리, 또는 'thank you' 같은 헛것 → 버림
     - 문장 첫머리(첫 소리 뒤 1.8초 안)의 한 단어짜리 조각이고 다음 섬이 --gapmax 초 안에 오면,
       '다음 섬 앞 0.6초'만 받아쓴 것(B)과 '조각+다음 섬 앞 0.6초'를 같이 받아쓴 것(AB)을 비교:
         · AB 와 B 의 단어가 똑같음 → 조각이 아무 말도 더하지 않음 = 헛시작 (Pro- → problem, Next → Next week)
         · 조각이 AB 첫 단어의 앞부분일 뿐 (Out → Outside) → 헛시작
         · 조각이 바로 앞에서 이미 한 말을 되풀이 (way → way if, home → home from work) → 버림
     - 그 밖에는 그대로 내보냄
  3. 붙잡느라 늦어진 시간은, 뒤에 오는 0.15초보다 긴 쉼을 줄여서 따라잡는다.
주의: 규칙은 이 40개 소리를 보며 정했으므로, 새 문장에서 다시 확인해야 한다.
결과: <out>/<폴더>/T1_00x.wav + <out>/report.json (버린 조각, 늦어진 시간, 받아쓰기 단어 오류율)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HOP, THR_DB, MERGE = 0.02, -45.0, 0.06      # 소리 크기 판정 (Kore 소리 최대 약 -10dB 기준 35dB 아래)
SHORT, TINY, MINGAP, ALONE = 0.6, 0.15, 0.15, 0.12
LOOK_B = 0.6          # 다음 말의 앞부분을 듣는 길이 (짧으면 Whisper 가 첫 단어를 잘못 들음)
START_ZONE = 1.8      # 헛시작은 문장 첫머리에만 생김 → 첫 소리 뒤 이 시간 안의 짧은 조각만 다음 말과 비교
FILL = {"um", "uh", "uhm", "er", "ah", "a", "hmm", "mm", "oh"}
HALLU = {"thank you", "thanks", "you", "thank you very much"}


def words(t: str) -> list[str]:
    return re.sub(r"[^a-z' ]", " ", t.lower()).split()


def islands(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    n = int(HOP * sr)
    fr = y[: len(y) // n * n].reshape(-1, n)
    on = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9) > THR_DB
    iv, i = [], 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        if iv and (i - iv[-1][1]) * HOP < MERGE:
            iv[-1][1] = j
        else:
            iv.append([i, j])
        i = j
    return [(a * HOP, b * HOP) for a, b in iv]


def plan(y16: np.ndarray, asr, gapmax: float, asr_s: float) -> list[dict]:
    sr = 16000
    iv = islands(y16, sr)
    cache = {}

    def text(a, b):
        if (a, b) not in cache:
            cache[(a, b)] = asr(y16[int(a * sr):int(b * sr)])
        return cache[(a, b)]

    P, last_kept = [], None             # last_kept: 마지막으로 내보낸 (딸깍 아닌) 섬
    for k, (s, e) in enumerate(iv):
        r = {"s": round(s, 2), "e": round(e, 2), "keep": True, "why": "", "avail": s}
        P.append(r)
        if e - s > SHORT:
            last_kept = (s, e)
            continue
        known = e + MERGE                     # 섬이 끝났다는 걸 알게 되는 시각
        if e - s < TINY:
            gp = s - iv[k - 1][1] if k else 9.0
            gn = iv[k + 1][0] - e if k + 1 < len(iv) else 9.0
            if min(gp, gn) >= ALONE:          # 앞뒤로 떨어져 있는 딸깍만 버림 (말 끝 자음 조각은 남김)
                r.update(keep=False, why="딸깍", avail=known)
            continue
        ta = text(s, e)
        wa, r["text"] = words(ta), ta
        r["avail"] = known + asr_s
        if not wa or " ".join(wa) in HALLU or all(w in FILL for w in wa):
            r.update(keep=False, why="군소리/헛것")
            continue
        pl = words(text(*last_kept))[-1:] if last_kept else []
        pl = pl[0] if pl else ""
        if len(wa) > 1 or s - iv[0][0] > START_ZONE:
            if len(wa) == 1 and len(wa[0]) >= 3 and pl != wa[0] and pl.endswith(wa[0]):
                r.update(keep=False, why=f"앞말 끝 되풀이 ({pl})")
                continue
            last_kept = (s, e)
            continue
        w = wa[0]
        if k + 1 < len(iv) and iv[k + 1][0] - e <= gapmax:
            bs, be = iv[k + 1]
            bl = min(be, bs + LOOK_B)
            wb, wab = words(text(bs, bl)), words(text(s, bl))
            r["avail"] = max(r["avail"], bl + asr_s)
            r["next"] = f"B={' '.join(wb)} | AB={' '.join(wab)}"
            ctx = wab[0] if len(wab) == len(wb) + 1 and wab[1:] == wb else w
            if wb and wab == wb:
                r.update(keep=False, why="헛시작 (다음 말에 흡수됨)")
                continue
            if (wb and len(wab) == len(wb) and len(wab[0]) > len(w) and wab[0].startswith(w)
                    and wb[0][-3:] == wab[0][-3:]):
                r.update(keep=False, why=f"헛시작 ({w} → {wab[0]})")
                continue
            if pl and len(ctx) >= 3 and (ctx == pl or pl.endswith(ctx)):
                r.update(keep=False, why=f"앞말 되풀이 ({ctx})")
                continue
        else:
            r["avail"] = max(r["avail"], e + gapmax)   # 다음 말이 안 오는 걸 확인할 때까지
            if len(w) >= 3 and pl != w and pl.endswith(w):
                r.update(keep=False, why=f"앞말 끝 되풀이 ({pl})")
                continue
        last_kept = (s, e)
    return P


def render(y: np.ndarray, sr: int, P: list[dict], pad: float = 0.03):
    """남긴 섬을 '가능한 한 원래 시각에' 다시 배치. 원래보다 일찍은 못 내보냄 (실시간)."""
    out = np.zeros(len(y) + int(6 * sr), np.float32)
    gate, prev, placed = 0.0, None, []
    fade = int(0.01 * sr)
    for i, r in enumerate(P):
        gate = max(gate, r["avail"])
        if not r["keep"]:
            continue
        s, e = r["s"], r["e"]
        o = max(s, gate)
        if prev:
            ps, pe, po_end = prev
            o = max(o, po_end + min(s - pe, MINGAP))
        a = max(0.0, s - pad) if not prev else max(prev[1], s - pad)
        b = min(len(y) / sr, e + pad)
        if i + 1 < len(P):
            b = min(b, P[i + 1]["s"])
        seg = y[int(a * sr):int(b * sr)].copy()
        if len(seg) > 2 * fade:
            seg[:fade] *= np.linspace(0, 1, fade)
            seg[-fade:] *= np.linspace(1, 0, fade)
        st = int((o - (s - a)) * sr)
        out[st:st + len(seg)] += seg
        placed.append({"s": s, "e": e, "o": round(o, 3), "delay": round(o - s, 3)})
        prev = (s, e, o + (e - s))
    end = int((prev[2] + 0.4) * sr) if prev else len(y)
    return out[:end], placed


def wer(hyp: str, ref: str) -> float:
    h, r = words(hyp), words(ref)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        nd = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            nd[j] = min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (r[i - 1] != h[j - 1]))
        d = nd
    return d[-1] / max(1, len(r))


def main():
    import librosa
    import soundfile as sf
    from pipeline import stt
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="/root/gem_tmp/trim")
    ap.add_argument("--gapmax", type=float, nargs="+", default=[0.4, 0.8])
    ap.add_argument("--asr_s", type=float, default=0.12, help="짧은 조각 받아쓰기 1번에 걸리는 시간(가정)")
    a = ap.parse_args()
    m = stt.load()

    def asr(seg):
        z = np.zeros(3200, np.float32)
        segs, _ = m.transcribe(np.concatenate([z, seg, z]), language="en", beam_size=1, vad_filter=False,
                               condition_on_previous_text=False, no_speech_threshold=0.9)
        return " ".join(x.text.strip() for x in segs).strip()

    def full(y16):
        segs, _ = m.transcribe(y16, language="en", beam_size=5, vad_filter=False, condition_on_previous_text=False)
        return " ".join(x.text.strip() for x in segs).strip()

    rep = {}
    for d in map(Path, a.dirs):
        tim = json.loads((d / "timings.json").read_text())
        for f in sorted(d.glob("T1_*.wav")):
            sid = f.stem
            y, sr = sf.read(f, dtype="float32")
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
            base = rep.setdefault(f"{d.name}/{sid}", {"ref": tim[sid]["text_out"], "orig_text": full(y16),
                                                       "orig_first": None, "orig_end": None, "runs": {}})
            iv = islands(y16, 16000)
            base["orig_first"], base["orig_end"] = round(iv[0][0], 2), round(iv[-1][1], 2)
            base["orig_wer"] = round(wer(base["orig_text"], base["ref"]), 3)
            for g in a.gapmax:
                P = plan(y16, asr, g, a.asr_s)
                yo, placed = render(y, sr, P)
                od = Path(a.out) / f"g{g}" / d.name
                od.mkdir(parents=True, exist_ok=True)
                sf.write(od / f"{sid}.wav", yo, sr)
                t = full(librosa.resample(yo, orig_sr=sr, target_sr=16000))
                base["runs"][str(g)] = {
                    "dropped": [[r["s"], r["e"], r.get("text", ""), r["why"]] for r in P if not r["keep"]],
                    "first_delay": round(placed[0]["o"] - iv[0][0], 3) if placed else None,
                    "end_delay": round(placed[-1]["o"] + placed[-1]["e"] - placed[-1]["s"] - iv[-1][1], 3),
                    "max_delay": max(p["delay"] for p in placed), "text": t, "wer": round(wer(t, base["ref"]), 3)}
            print(f"[trim] {d.name}/{sid} 원래 오류율 {base['orig_wer']:.2f} → " + " · ".join(
                f"g{g}: 버림 {len(v['dropped'])} 오류율 {v['wer']:.2f} 첫소리 {v['first_delay']:+.2f}s 끝 {v['end_delay']:+.2f}s"
                for g, v in base["runs"].items()), flush=True)
    (Path(a.out) / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[trim] 끝", flush=True)


if __name__ == "__main__":
    main()
