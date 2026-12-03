"""합성 설정·참조 음성 비교 실험 — 목소리 유사도와 말 흐름(문장 중간 쉼·속도)을 함께 잰다.

조건마다 평가 문장(T1 20개)을 --reps 번씩 합성해 평균 (1회 측정보다 잡음이 적음).
모든 조건이 같은 무작위 시드를 써서, 운이 아니라 설정 차이만 비교된다.
0% 기준(가장 비슷한 내장 화자)은 --nearest 로 고정 (기본: 첫 평가 eval_sim3 에서 뽑힌 3명).

  점수: 0% = 가장 비슷한 내장 화자, 100% = 실제 내 녹음끼리
  쉼:   문장 중간에 0.15초 이상 소리가 끊긴 횟수 / 쉰 시간 비율 (실제 녹음과 비교)

실행: bash runpod/bg.sh synth python scripts/eval_synthesis.py --ft models/ft_all.pth   (4090 약 10~15분)
결과: eval_synth/results.json + 조건별 합성 음성(첫 번째 반복분)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import config, tts
from pipeline import prosody as P
from pipeline.corpus import corpus_dir, is_fluent, pick_refs, read_meta
from pipeline.speaker_verify import embed, verifiers

GEN_EVAL = dict(temperature=0.65, top_p=0.85, top_k=50, repetition_penalty=5.0)   # 지금까지 평가(eval_similarity)에 쓴 값
GEN_APP = dict(temperature=0.75, top_p=0.85, top_k=50, repetition_penalty=10.0)   # 앱 실시간 스트리밍 (XTTS 기본값)
CONDITIONS = [  # (이름, 설명, 참조 세트, 생성 설정)
    ("A", "평가 설정 (온도 0.65·반복억제 5)", "mix45", GEN_EVAL),
    ("B", "앱 실시간 설정 (온도 0.75·반복억제 10)", "mix45", GEN_APP),
    ("C", "온도 0.5·반복억제 10", "mix45", dict(GEN_APP, temperature=0.5)),
    ("D", "온도 0.65·반복억제 10", "mix45", dict(GEN_APP, temperature=0.65)),
    ("E", "B + 영어 참조만", "en45", GEN_APP),
    ("F", "B + 참조 90초", "mix90", GEN_APP),
    ("G", "B + 끊김 없는 참조", "fluent45", GEN_APP),
]
FLOW = ("rate", "pauses", "pause_ratio")


def flow(y, sr, text, lang):
    import librosa
    y16 = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else y
    n, ratio = P.pause_stats(y16, 16000)
    return {"rate": P.extract(y16, text=text, lang=lang).speech_rate or 0.0, "pauses": n, "pause_ratio": ratio}


def aggregate(rows, keys):
    """문장별 값 → 언어별 평균 (+ 유사도는 표준오차)."""
    out = {}
    for k in keys:
        for lg in ("all", "ko", "en"):
            v = [r["sim"][k] for r in rows if lg == "all" or r["lang"] == lg]
            out[f"{k}_{lg}"] = float(np.mean(v))
            out[f"{k}_{lg}_se"] = float(np.std(v) / np.sqrt(len(v)))
    for lg in ("ko", "en"):
        for f in FLOW:
            out[f"{f}_{lg}"] = float(np.mean([r[f] for r in rows if r["lang"] == lg]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ft", default=config.XTTS_FT or str(config.MODEL_DIR / "ft_all.pth"))
    ap.add_argument("--name", default="hyunseo", help="data/corpus/<이름>")
    ap.add_argument("--reps", type=int, default=3, help="문장마다 합성 횟수")
    ap.add_argument("--only", nargs="*", default=None, help="일부 조건만 (예: A B)")
    ap.add_argument("--nearest", nargs="*", default=["Barbora MacLean", "Uta Obando", "Narelle Moon"])
    ap.add_argument("--out", default=str(config.ROOT / "eval_synth"))
    a = ap.parse_args()

    import torch
    config.XTTS_FT = a.ft
    vs = verifiers()
    corpus = corpus_dir(a.name)
    test = read_meta(corpus / "test.csv")
    if not test:
        raise SystemExit(f"평가 문장이 없어요: {corpus / 'test.csv'} — 먼저 python scripts/prep_corpus.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conds = [c for c in CONDITIONS if not a.only or c[0] in a.only]

    # 1) 실제 녹음: 100% 기준 + 실제 말 흐름
    real = []
    for r in test:
        y, sr = sf.read(corpus / r["audio_file"], dtype="float32")
        real.append({"lang": r["language"], "emb": embed(y, sr, vs), **flow(y, sr, r["text"], r["language"])})
    cen = {k: np.mean([x["emb"][k] for x in real], 0) for k in vs}
    cen = {k: v / np.linalg.norm(v) for k, v in cen.items()}
    for i, x in enumerate(real):  # 자기 자신을 뺀 나머지 실제 녹음 평균과 비교
        x["sim"] = {}
        for k in vs:
            o = np.mean([y["emb"][k] for j, y in enumerate(real) if j != i], 0)
            x["sim"][k] = float(x["emb"][k] @ o / np.linalg.norm(o))
    res = {"real": aggregate(real, vs)}
    print(f"평가 문장 {len(test)}개 · 반복 {a.reps}회 · 조건 {[c[0] for c in conds]} · 모델 {a.ft}", flush=True)

    m = tts.load()

    def run(g, s, gen, reps, save=None):
        rows = []
        for i, r in enumerate(test):
            sims, flows = [], []
            for rep in range(reps):
                torch.manual_seed(1000 * rep + i)  # 조건끼리 같은 시드
                wav = tts.synthesize(r["text"], g, s, lang=r["language"], **gen)
                if save is not None and rep == 0:
                    save.mkdir(exist_ok=True)
                    sf.write(save / Path(r["audio_file"]).name, wav, config.TTS_SAMPLE_RATE)
                e = embed(wav, config.TTS_SAMPLE_RATE, vs)
                sims.append({k: float(e[k] @ cen[k]) for k in vs})
                flows.append(flow(wav, config.TTS_SAMPLE_RATE, r["text"], r["language"]))
            rows.append({"lang": r["language"], "sim": {k: float(np.mean([x[k] for x in sims])) for k in vs},
                         **{f: float(np.mean([x[f] for x in flows])) for f in FLOW}})
        return rows

    # 2) 0% 기준: 고정된 내장 화자 (평가 설정으로 1회씩)
    spk = m.speaker_manager.speakers
    near = []
    for nm in a.nearest:
        d = spk[nm]
        near.append(aggregate(run(d["gpt_cond_latent"].cpu().numpy(), d["speaker_embedding"].cpu().numpy(),
                                  GEN_EVAL, 1), vs))
    res["nearest"] = {k: float(np.mean([n[k] for n in near])) for k in near[0]}
    print(f"0% 기준 화자: {a.nearest}", flush=True)

    # 3) 참조 세트
    need = {c[2] for c in conds}
    makers = {"mix45": lambda: pick_refs(corpus, 45), "mix90": lambda: pick_refs(corpus, 90),
              "en45": lambda: pick_refs(corpus, 45, langs=("en",)), "fluent45": lambda: pick_refs(corpus, 45, keep=is_fluent)}
    refsets = {k: makers[k]() for k in makers if k in need}
    latents = {k: tts.conditioning_from_files(v) for k, v in refsets.items()}
    for k, v in refsets.items():
        print(f"참조 {k}: {len(v)}개 ({sum(sf.info(f).duration for f in v):.0f}초)", flush=True)

    # 4) 조건별 합성
    for name, desc, ref, gen in conds:
        g, s = latents[ref]
        res[name] = aggregate(run(g, s, gen, a.reps, save=out / name), vs)
        print(f"[done] {name} {desc}", flush=True)

    # 5) 정규화 + 표
    def norm(name, key):
        k, lg = key.split("_")
        lo, hi = res["nearest"][key], res["real"][key]
        return 100 * (res[name][key] - lo) / (hi - lo), 100 * res[name][f"{key}_se"] / (hi - lo)

    v0 = "ecapa" if "ecapa" in vs else "wavlm"
    print(f"\n점수: 0% = 가장 비슷한 내장 화자, 100% = 실제 내 녹음 ({v0.upper()} ± 표준오차) · 쉼 = 문장당 0.15초 이상 끊김")
    print(f"{'조건':4s} {'설명':28s} {v0+' 전체':>14s} {'한국어':>7s} {'영어':>7s} {'wavlm':>7s} │ {'영어속도':>7s} {'영어쉼':>6s} {'쉼비율':>6s} │ {'한국어속도':>8s} {'한국어쉼':>7s}")
    rows_print = [("실제", "실제 내 녹음", "real")] + [(c[0], c[1], c[0]) for c in conds]
    table = {}
    for label, desc, key in rows_print:
        r = res[key]
        if key == "real":
            sa, sk, se, wv = "100.0", "100.0", "100.0", "100.0"
        else:
            n_all, n_se = norm(key, f"{v0}_all")
            sa = f"{n_all:5.1f}±{n_se:3.1f}"
            sk, se = f"{norm(key, f'{v0}_ko')[0]:5.1f}", f"{norm(key, f'{v0}_en')[0]:5.1f}"
            wv = f"{norm(key, 'wavlm_all')[0]:5.1f}"
            table[key] = {"desc": desc, f"{v0}_all": round(n_all, 1), f"{v0}_all_se": round(n_se, 1),
                          f"{v0}_ko": float(sk), f"{v0}_en": float(se), "wavlm_all": float(wv),
                          **{f"{f}_{lg}": round(r[f"{f}_{lg}"], 3) for f in FLOW for lg in ("en", "ko")}}
        print(f"{label:4s} {desc:28s} {sa:>14s} {sk:>7s} {se:>7s} {wv:>7s} │ {r['rate_en']:7.2f} {r['pauses_en']:6.2f} "
              f"{100 * r['pause_ratio_en']:5.1f}% │ {r['rate_ko']:8.2f} {r['pauses_ko']:7.2f}")

    with open(out / "results.json", "w", encoding="utf-8") as fh:
        json.dump({"model": a.ft, "reps": a.reps, "nearest": a.nearest, "refsets": refsets,
                   "conditions": {c[0]: {"desc": c[1], "ref": c[2], "gen": c[3]} for c in conds},
                   "raw": res, "table": table}, fh, ensure_ascii=False, indent=1)
    print("저장:", out / "results.json")


if __name__ == "__main__":
    main()
