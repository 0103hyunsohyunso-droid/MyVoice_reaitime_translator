"""목소리 유사도 평가 — XTTS와 무관한 화자 인증 모델 2개(WavLM-SV, ECAPA-TDNN)로 잰다.

코사인 점수는 다른 사람끼리도 0.8~0.9가 나와서 절대값으로는 해석이 어렵다.
그래서 두 기준점 사이에서 어디쯤인지로 정규화한다:
   0 = 'nearest'  : XTTS 내장 화자 58명 중 나와 가장 비슷한 3명 (가장 비슷한 남)
   1 = 'real'     : 실제 내 녹음끼리 (다른 문장)
   정규화 점수 = (s − nearest) / (real − nearest)   → 0% = 남, 100% = 나

비교 대상
  old       : 기존 등록 프로필 (브라우저 녹음 문단) + 기본 XTTS
  zs_A      : 새 녹음(학습용 문장) 일부를 참조로 쓴 기본 XTTS (제로샷)
  ft_<태그> : 파인튜닝 모델 + 같은 참조

실행: python scripts/eval_similarity.py --ft models/ft_all.pth models/ft_all_dec.pth --out eval_sim3
      (old 비교를 하려면 profiles/이현서/ 도 올려 둘 것. speechbrain 이 없으면 ECAPA는 건너뜀)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import config, tts
from pipeline.corpus import corpus_dir, pick_refs, read_meta
from pipeline.profile import Profile, list_profiles
from pipeline.speaker_verify import embed as _embed
from pipeline.speaker_verify import verifiers

VERIFIERS = {}  # main() 에서 채움 (speechbrain 없으면 ECAPA 제외)


def embed(y, sr):
    return _embed(y, sr, VERIFIERS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="hyunseo")
    ap.add_argument("--profile", default=None, help="기존 등록 프로필 이름 (old 비교용)")
    ap.add_argument("--ft", nargs="*", default=[])
    ap.add_argument("--out", default=str(config.ROOT / "eval_sim"))
    ap.add_argument("--n_nearest", type=int, default=3)
    ap.add_argument("--save_profile", default=None, help="제로샷 참조 latent를 이 이름의 프로필로 저장")
    a = ap.parse_args()

    VERIFIERS.update(verifiers())

    corpus = corpus_dir(a.name)
    test = read_meta(corpus / "test.csv")
    if not test:  # T 블록이 없으면 학습에서 뺀 val 문장 사용
        for lg in ("ko", "en"):
            test += [dict(r, language=lg) for r in read_meta(corpus / f"val_{lg}.csv")]
    print(f"시험 문장 {len(test)}개", flush=True)
    real = {r["audio_file"]: embed(*sf.read(corpus / r["audio_file"])) for r in test}
    cen = {k: np.mean([e[k] for e in real.values()], 0) for k in VERIFIERS}
    cen = {k: v / np.linalg.norm(v) for k, v in cen.items()}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = {}  # name -> verifier -> lang -> mean cosine to centroid

    def summarize(name, rows):
        res = {}
        for k in VERIFIERS:
            res[k] = {"all": float(np.mean([x[1][k] for x in rows]))}
            for lg in ("ko", "en"):
                v = [x[1][k] for x in rows if x[0] == lg]
                if v:
                    res[k][lg] = float(np.mean(v))
        raw[name] = res
        print(f"{name:14s} " + "  ".join(f"{k}: " + " ".join(f"{lg}={v:.3f}" for lg, v in res[k].items())
                                         for k in VERIFIERS), flush=True)

    # 1) real: 같은 문장을 뺀 나머지 실제 녹음 평균과 비교
    rows = []
    for r in test:
        sc = {}
        for k in VERIFIERS:
            o = np.mean([e[k] for f, e in real.items() if f != r["audio_file"]], 0)
            sc[k] = float(real[r["audio_file"]][k] @ o / np.linalg.norm(o))
        rows.append((r["language"], sc))
    summarize("real", rows)

    def run(name, synth):
        (out / name).mkdir(exist_ok=True)
        rows = []
        for r in test:
            wav = synth(r["text"], r["language"])
            sf.write(out / name / Path(r["audio_file"]).name, wav, config.TTS_SAMPLE_RATE)
            e = embed(wav, config.TTS_SAMPLE_RATE)
            rows.append((r["language"], {k: float(e[k] @ cen[k]) for k in VERIFIERS}))
        summarize(name, rows)

    m = tts.load()
    mk = lambda g, s: (lambda text, lg: tts.synthesize(text, g, s, lang=lg))  # noqa: E731
    tts.apply_finetune(m, None)

    # 2) nearest: 내장 화자 중 나와 가장 비슷한 n명 (짧은 문장 1개씩으로 고른 뒤, 시험 문장 전체 합성)
    spk = m.speaker_manager.speakers if getattr(m, "speaker_manager", None) else {}
    probe = next((r for r in test if r["language"] == "en"), test[0])
    ranked = []
    for nm, d in spk.items():
        w = tts.synthesize(probe["text"], d["gpt_cond_latent"].cpu().numpy(), d["speaker_embedding"].cpu().numpy(),
                           lang=probe["language"])
        e = embed(w, config.TTS_SAMPLE_RATE)
        ranked.append((float(np.mean([e[k] @ cen[k] for k in VERIFIERS])), nm))
    ranked.sort(reverse=True)
    near = [nm for _, nm in ranked[: a.n_nearest]]
    print(f"내장 화자 {len(spk)}명 중 가장 비슷한 {a.n_nearest}명: {near}", flush=True)
    rows_all = []
    for nm in near:
        d = spk[nm]
        run(f"nearest_{nm.replace(' ', '_')}", mk(d["gpt_cond_latent"].cpu().numpy(), d["speaker_embedding"].cpu().numpy()))
        rows_all.append(raw[f"nearest_{nm.replace(' ', '_')}"])
    raw["nearest"] = {k: {lg: float(np.mean([r[k][lg] for r in rows_all])) for lg in rows_all[0][k]} for k in VERIFIERS}

    # 3) 비교 대상
    pname = a.profile or (list_profiles()[0]["name"] if list_profiles() else None)
    if pname:
        p = Profile(pname)
        run("old", mk(p.latents["neutral"], p.speaker_embedding))
    refs = pick_refs(corpus)
    print(f"참조 {len(refs)}개 ({sum(sf.info(f).duration for f in refs):.0f}초)", flush=True)
    g, s = tts.conditioning_from_files(refs)
    run("zs_A", mk(g, s))
    if a.save_profile and pname:
        dst = config.PROFILE_DIR / a.save_profile
        if not dst.exists():
            shutil.copytree(config.PROFILE_DIR / pname, dst)
        np.save(dst / "gpt_latent_neutral.npy", g)
        np.save(dst / "speaker_embedding.npy", s)
    for f in a.ft:
        tts.apply_finetune(m, f)
        g, s = tts.conditioning_from_files(refs)
        run(Path(f).stem, mk(g, s))
        np.save(out / f"{Path(f).stem}_gpt_latent.npy", g)
        np.save(out / f"{Path(f).stem}_speaker_embedding.npy", s)
    tts.apply_finetune(m, None)

    # 4) 정규화 표: 0% = 가장 비슷한 남, 100% = 실제 나
    print("\n정규화 점수 (0% = 가장 비슷한 내장 화자, 100% = 실제 내 녹음)")
    norm = {}
    for name in [n for n in raw if not n.startswith("nearest_")]:
        norm[name] = {}
        for k in VERIFIERS:
            for lg in raw["real"][k]:
                lo, hi = raw["nearest"][k][lg], raw["real"][k][lg]
                norm[name][f"{k}_{lg}"] = round(100 * (raw[name][k][lg] - lo) / (hi - lo), 1)
        print(f"{name:14s} " + "  ".join(f"{c}={v:5.1f}%" for c, v in norm[name].items()))

    with open(out / "results.json", "w", encoding="utf-8") as fh:
        json.dump({"refs": refs, "nearest": near, "n_test": len(test), "raw": raw, "normalized": norm},
                  fh, ensure_ascii=False, indent=1)
    print("저장:", out / "results.json")


if __name__ == "__main__":
    main()
