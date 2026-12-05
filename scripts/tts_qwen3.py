"""A 경로 실험: Qwen3-TTS 로 내 목소리 영어 만들기 (제로샷 / 파인튜닝) — XTTS 와 같은 기준으로 비교.

왜 Qwen3-TTS?
  - Apache-2.0 (상업적 사용 가능. XTTS-v2 는 비상업 전용)
  - 첫 소리까지 약 0.1초라고 발표 (vLLM-Omni 스트리밍 기준, 우리 GPU에서는 직접 재야 함)
  - 한국어 참조 → 영어 출력 교차 언어 성능이 좋다고 보고 (기술 보고서 Table 7)

두 가지를 만든다
  1) tts  : T 블록 영어 문장 10개 합성 → 포스터 표(eval_sim3, 영어 92.9%)와 바로 비교  → out/tts/<태그>/
  2) s2st : v1 이 번역한 영어 문장(out/s2st/v1/timings.json 의 text_out)을 같은 문장으로 합성
            → 'A 빠른 캐스케이드'의 목소리 쪽 결과 (지연은 스트리밍 서버로 따로 잼)          → out/s2st/a_qwen/

참조 음성: 학습용 코퍼스에서 '내 영어 녹음' 중 끊김 없는 문장 (목표 언어와 같은 언어의 참조가 화자 혼동을 줄인다는 보고)
  · Qwen3-TTS 는 참조를 한 개만 받으므로 여러 문장을 이어 붙여 하나로 만든다 (대본도 이어 붙임).

실행 (RunPod):
  pip install -U qwen-tts                       # 별도 가상환경 권장 (transformers 버전 고정됨)
  python scripts/tts_qwen3.py --tag qwen_zs                         # 제로샷
  python scripts/tts_qwen3.py --tag qwen_ft --ckpt runs/qwen_ft/checkpoint-epoch-9 --speaker hyunseo   # 파인튜닝
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import config
from pipeline import s2st_eval as S
from pipeline.corpus import corpus_dir, is_fluent, read_meta


def build_reference(corpus: Path, seconds: float, out_wav: Path) -> tuple[str, str]:
    """끊김 없는 내 영어 녹음 몇 개를 이어 붙여 참조 하나로. (경로, 대본) 반환."""
    rows = [r for r in read_meta(corpus / "train_en.csv") if is_fluent(corpus / r["audio_file"])]
    rows.sort(key=lambda r: -sf.info(corpus / r["audio_file"]).duration)
    pieces, texts, tot, sr = [], [], 0.0, 24000
    gap = np.zeros(int(0.25 * sr), np.float32)
    import librosa
    for r in rows:
        y, s = sf.read(corpus / r["audio_file"], dtype="float32")
        if s != sr:
            y = librosa.resample(y, orig_sr=s, target_sr=sr)
        pieces += [y, gap]
        texts.append(r["text"].strip())
        tot += len(y) / sr
        if tot >= seconds:
            break
    if not pieces:
        raise SystemExit(f"영어 학습 녹음이 없어요: {corpus}/train_en.csv — 먼저 python scripts/prep_corpus.py")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, np.concatenate(pieces), sr)
    return str(out_wav), " ".join(texts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--ckpt", default=None, help="파인튜닝 체크포인트 폴더 (주면 custom voice 방식으로 합성)")
    ap.add_argument("--speaker", default="hyunseo", help="파인튜닝 때 쓴 speaker_name")
    ap.add_argument("--language", default="English", help="English | Auto (파인튜닝 모델은 Auto 도 비교)")
    ap.add_argument("--corpus", default="hyunseo")
    ap.add_argument("--ref_seconds", type=float, default=12.0)
    ap.add_argument("--x_vector_only", action="store_true", help="대본 없이 음색 벡터만 쓰는 제로샷")
    ap.add_argument("--s2st_src", default=str(config.ROOT / "out" / "s2st" / "v1" / "timings.json"))
    a = ap.parse_args()

    import torch
    from qwen_tts import Qwen3TTSModel
    attn = "flash_attention_2"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        attn = "sdpa"
    m = Qwen3TTSModel.from_pretrained(a.ckpt or a.model, device_map="cuda:0", dtype=torch.bfloat16,
                                      attn_implementation=attn)

    if a.ckpt:
        def synth(text):
            w, sr = m.generate_custom_voice(text=text, speaker=a.speaker, language=a.language)
            return w[0], sr
        ref_info = {"ckpt": a.ckpt, "speaker": a.speaker}
    else:
        ref_wav, ref_text = build_reference(corpus_dir(a.corpus), a.ref_seconds,
                                            config.ROOT / "out" / "refs" / f"{a.tag}_ref_en.wav")
        prompt = m.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=None if a.x_vector_only else ref_text,
                                             x_vector_only_mode=a.x_vector_only)

        def synth(text):
            w, sr = m.generate_voice_clone(text=text, language=a.language, voice_clone_prompt=prompt,
                                           non_streaming_mode=True)
            return w[0], sr
        ref_info = {"ref_wav": ref_wav, "ref_seconds": a.ref_seconds, "x_vector_only": a.x_vector_only}

    synth("Hello, nice to meet you.")   # 예열 (첫 호출만 느림)

    # 1) TTS만: T 블록 영어 문장 → 포스터와 같은 비교 (KO 번호 이름으로 저장해 eval_s2st 로 바로 채점)
    t = S.t_block()
    out_tts = config.ROOT / "out" / "tts" / a.tag
    out_tts.mkdir(parents=True, exist_ok=True)
    rtf = []
    import time
    for i, j in S.KO_TO_EN.items():
        if j is None:
            continue
        t0 = time.perf_counter()
        w, sr = synth(t[j]["text"])
        rtf.append((time.perf_counter() - t0) / (len(w) / sr))
        sf.write(out_tts / f"T1_{i:03d}.wav", w, sr)
    print(f"[tts] {out_tts} · 실시간 배율(RTF, 1보다 작으면 실시간보다 빠름) 중앙값 {np.median(rtf):.2f}", flush=True)

    # 2) S2ST: v1 이 번역한 문장을 그대로 내 목소리로 (번역 품질은 같게 두고 목소리만 비교)
    src = Path(a.s2st_src)
    if src.exists():
        tim_src = json.loads(src.read_text(encoding="utf-8"))
        out_s = config.ROOT / "out" / "s2st" / f"a_{a.tag}"
        out_s.mkdir(parents=True, exist_ok=True)
        tim = {}
        for k, v in tim_src.items():
            if not v.get("text_out"):
                continue
            w, sr = synth(v["text_out"])
            sf.write(out_s / f"{k}.wav", w, sr)
            tim[k] = {"text_in": v.get("text_in"), "text_out": v["text_out"], "tts": a.tag}
        (out_s / "timings.json").write_text(json.dumps(tim, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[s2st] {out_s} (지연은 스트리밍 서버 측정에서 따로 기록)", flush=True)
    (out_tts / "info.json").write_text(json.dumps(dict(ref_info, model=a.model, language=a.language,
                                                       rtf_median=float(np.median(rtf))), ensure_ascii=False, indent=1),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
