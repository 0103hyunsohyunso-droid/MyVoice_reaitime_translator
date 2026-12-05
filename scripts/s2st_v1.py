"""v1 기준선 측정: 지금 파이프라인으로 T 블록 한국어 10문장을 번역해 영어 음성 + 지연을 기록한다.

실제 앱과 같은 흐름
  말 끝 → (VAD 침묵 0.6초 기다림) → Whisper → 감정·운율 → Gemini 번역 → XTTS 스트리밍 첫 청크
그래서 '말 끝 → 첫 소리' = VAD 침묵 대기(0.6초) + 서버 처리 시간(첫 청크까지).
포스터의 '≈1초'는 뒤쪽(서버 처리)만 잰 값이라, 여기서는 앞의 0.6초까지 더해 정직하게 잰다.
휴대폰 ↔ 서버 네트워크 시간은 빠져 있다 (다른 방식과 비교할 때 표에 따로 적기).

실행 (RunPod, 파인튜닝 모델용 프로필은 make_profile.py 로 만든 것):
  MYVOICE_XTTS_FT=models/ft_all.pth python scripts/s2st_v1.py --profile 이현서_ft
결과: out/s2st/v1/T1_00x.wav + timings.json  →  python scripts/eval_s2st.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import audio, config
from pipeline import s2st_eval as S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="profiles/<이름> (파인튜닝 모델로 만든 프로필)")
    ap.add_argument("--real_dir", default=str(config.ROOT / "eval_real"), help="T1_000~ 실제 녹음 폴더")
    ap.add_argument("--out", default=str(config.ROOT / "out" / "s2st" / "v1"))
    ap.add_argument("--no-transfer", action="store_true", help="감정·운율 반영 끄기 (비교용)")
    a = ap.parse_args()

    from pipeline.engine import Engine
    eng = Engine()
    eng.warmup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sr = config.SAMPLE_RATE
    vad_wait = config.VAD_SILENCE_END_MS
    tim = {}
    for it in S.ko_items():
        y = audio.load(Path(a.real_dir) / f"{it['id']}.wav", sr=sr)
        s0, s1 = S.speech_bounds(y, sr)
        # 앱의 VAD가 넘겨 주는 모양과 맞춤: 말 시작 0.3초 전 ~ 말 끝 + 침묵 0.6초
        seg = y[int(max(0.0, s0 - 0.3) * sr): int(s1 * sr)]
        seg = np.concatenate([seg, np.zeros(int(vad_wait / 1000 * sr), np.float32)])
        meta, done, chunks = {}, {}, []
        for kind, data in eng.process_stream(seg, a.profile, emotion_transfer=not a.no_transfer):
            if kind == "meta":
                meta = data
            elif kind == "audio":
                chunks.append(data)
            else:
                done = data
        if not chunks:
            print(it["id"], "출력 없음 (인식 실패?)", flush=True)
            continue
        sf.write(out / f"{it['id']}.wav", np.concatenate(chunks), config.TTS_SAMPLE_RATE)
        t = done.get("timings", {})
        first = t.get("first_audio_ms")
        tim[it["id"]] = {
            "lag_end_ms": vad_wait + first,
            "lag_start_ms": round((s1 - s0) * 1000) + vad_wait + first,
            "server_first_audio_ms": first,
            "text_in": meta.get("text"), "text_out": meta.get("translation"),
            "translator": meta.get("translator"), "emotion": meta.get("emotion"), "timings": t,
        }
        print(it["id"], f"말 끝→첫 소리 {vad_wait + first} ms (VAD {vad_wait} + 서버 {first})",
              "|", meta.get("text"), "→", meta.get("translation"), flush=True)
    (out / "timings.json").write_text(json.dumps(tim, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out)


if __name__ == "__main__":
    main()
