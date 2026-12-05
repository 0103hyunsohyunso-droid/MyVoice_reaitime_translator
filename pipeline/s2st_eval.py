"""음성→음성 번역(S2ST) 방식 비교 평가 — 공통 함수.

v2에서 비교할 방식들(v1 XTTS 캐스케이드, A 빠른 캐스케이드, Gemini Live Translate, B Gemini+음성 변환)을
**같은 입력 · 같은 기준**으로 잰다. 포스터의 목소리 유사도 표와 숫자가 이어지도록 기준점도 그대로 쓴다.

  입력  : 평가 전용 T 블록의 한국어 실제 녹음 10개 (T1_000~T1_009, 학습에 쓰지 않은 문장)
  출력  : 각 방식이 만든 영어 음성   <root>/<방식>/T1_00x.wav  +  <root>/<방식>/timings.json
  지표  :
    - 목소리 유사도: ECAPA·WavLM 코사인 → 포스터와 같은 정규화
          0% = XTTS 내장 화자 중 나와 가장 비슷한 남,  100% = 실제 내 영어 녹음
    - 지연: 말 끝 → 첫 영어 소리 (음수 = 내가 아직 말하는 중에 이미 영어가 시작 = 동시통역)
            말 시작 → 첫 영어 소리
    - 번역: 그 방식이 말한 영어 문장 vs T 블록 영어 문장 (chrF, 참고용 — 정답 번역이 하나가 아니라서)

timings.json 형식 (방식마다 같은 모양):
  {"T1_000": {"lag_end_ms": 1650, "lag_start_ms": 4420, "text_in": "...", "text_out": "...", ...}, ...}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import config

# 한국어 T 문장 번호 → 뜻이 같은 영어 T 문장 번호 (data/script.txt 의 T1 블록 순서 기준).
# 2번(화요일 약속)은 짝이 없고, 영어 18번(정문 6시 반)도 짝이 없다.
KO_TO_EN = {0: 10, 1: 11, 2: None, 3: 12, 4: 13, 5: 14, 6: 15, 7: 16, 8: 17, 9: 19}


def t_block(script: Path | None = None) -> list[dict]:
    """data/script.txt 의 '# T1' 블록 → [{"id": "T1_000", "text": ..., "lang": "ko"|"en"}, ...]."""
    script = Path(script or config.ROOT / "data" / "script.txt")
    lines, on = [], False
    for ln in script.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s.startswith("#"):
            on = s.lstrip("# ").startswith("T1")
            continue
        if on and s:
            lines.append(s)
    return [{"id": f"T1_{i:03d}", "text": t, "lang": "ko" if re.search(r"[가-힣]", t) else "en"}
            for i, t in enumerate(lines)]


def ko_items(script: Path | None = None) -> list[dict]:
    """번역 입력으로 쓰는 한국어 T 문장 + 참고 영어 번역(있으면)."""
    t = t_block(script)
    out = []
    for i, r in enumerate(t):
        if r["lang"] != "ko":
            continue
        j = KO_TO_EN.get(i)
        out.append(dict(r, ref_en=t[j]["text"] if j is not None and j < len(t) else None))
    return out


def speech_bounds(y: np.ndarray, sr: int, top_db: float = 35.0) -> tuple[float, float]:
    """실제로 말소리가 있는 구간의 (시작 초, 끝 초). 앞뒤 무음 제외."""
    import librosa
    iv = librosa.effects.split(np.asarray(y, np.float32), top_db=top_db)
    if len(iv) == 0:
        return 0.0, len(y) / sr
    return iv[0][0] / sr, iv[-1][1] / sr


def load_anchors(path: Path | None = None) -> dict:
    """포스터 평가(eval_similarity.py) 결과에서 기준점 읽기: {검증기: {언어: (가장 비슷한 남, 실제 나)}}.
    같은 T 블록·같은 검증 모델·같은 중심 벡터 방식이라 그대로 이어서 쓸 수 있다."""
    r = json.loads(Path(path or config.ROOT / "eval_sim3" / "results.json").read_text(encoding="utf-8"))
    raw = r["raw"]
    return {k: {lg: (raw["nearest"][k][lg], raw["real"][k][lg]) for lg in raw["real"][k]} for k in raw["real"]}


def normalize(cos: float, anchor: tuple[float, float]) -> float:
    lo, hi = anchor
    return 100.0 * (cos - lo) / (hi - lo)


def real_centroid(real_dir: Path, vs: dict) -> dict:
    """실제 내 T 녹음 20개의 임베딩 평균(길이 1). eval_similarity.py 의 cen 과 같은 정의."""
    import soundfile as sf
    from .speaker_verify import embed
    files = sorted(Path(real_dir).glob("T1_*.wav"))
    if not files:
        raise FileNotFoundError(f"{real_dir} 에 T1_*.wav 실제 녹음이 없어요")
    embs = [embed(*sf.read(f), vs) for f in files]
    cen = {k: np.mean([e[k] for e in embs], 0) for k in vs}
    return {k: v / np.linalg.norm(v) for k, v in cen.items()}


def chrf(hyp: str, ref: str) -> float | None:
    """문자 n-gram F 점수 (0~100). sacrebleu 가 없으면 None."""
    try:
        from sacrebleu.metrics import CHRF
    except ImportError:
        return None
    return float(CHRF().sentence_score(hyp, [ref]).score)


def score_system(sys_dir: Path, cen: dict, anchors: dict, vs: dict, items: list[dict]) -> dict:
    """한 방식의 출력 폴더 채점 → 문장별 결과 + 요약."""
    import soundfile as sf
    from .speaker_verify import embed
    sys_dir = Path(sys_dir)
    tim = {}
    if (sys_dir / "timings.json").exists():
        tim = json.loads((sys_dir / "timings.json").read_text(encoding="utf-8"))
    rows = []
    for it in items:
        f = sys_dir / f"{it['id']}.wav"
        if not f.exists():
            continue
        y, sr = sf.read(f, dtype="float32")
        e = embed(y, sr, vs)
        t = tim.get(it["id"], {})
        row = {"id": it["id"], "dur_s": round(len(y) / sr, 2)}
        for k in vs:
            c = float(e[k] @ cen[k])
            row[f"{k}_cos"] = round(c, 4)
            row[f"{k}_norm"] = round(normalize(c, anchors[k]["en"]), 1)
        for key in ("lag_end_ms", "lag_start_ms"):
            if t.get(key) is not None:
                row[key] = t[key]
        if t.get("text_out"):
            row["text_out"] = t["text_out"]
            if it.get("ref_en"):
                row["chrf"] = chrf(t["text_out"], it["ref_en"])
        rows.append(row)

    def med(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.median(v)), 1) if v else None

    def mean(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(v)), 1) if v else None

    summary = {"n": len(rows), "lag_end_ms_median": med("lag_end_ms"), "lag_start_ms_median": med("lag_start_ms"),
               "chrf_mean": mean("chrf")}
    for k in vs:
        summary[f"{k}_norm_mean"] = mean(f"{k}_norm")
    return {"summary": summary, "rows": rows}
