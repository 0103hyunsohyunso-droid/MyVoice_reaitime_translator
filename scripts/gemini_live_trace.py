"""Gemini Live Translate 가 보내는 메시지를 하나하나 기록 — 문장 첫머리 버벅임('this p-p-problem') 원인 찾기.

  .venv/bin/python scripts/gemini_live_trace.py --only T1_000 T1_001 T1_002 [--voice Kore]

의심: 동시통역이라 말을 다 듣기 전에 먼저 말을 시작했다가, 생각을 고치면 '앞 소리 버려'(interrupted) 신호를 보내고
다시 말한다. 우리 코드는 이 신호를 무시하고 받은 소리를 전부 이어 붙이므로, 버려야 할 첫머리까지 들린다.
→ 메시지마다 도착 시각 · 소리 길이 · interrupted · generation_complete · turn_complete · 자막 조각을 기록해 확인.
결과: logs/gemini_trace/<문장>.json (숫자·자막만, 소리는 저장하지 않음)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import audio  # noqa: E402
from pipeline import s2st_eval as S  # noqa: E402
from s2st_gemini_live import CHUNK_S, IN_SR, OUT_SR, api_key, pcm16  # noqa: E402

FIELDS = ("interrupted", "generation_complete", "turn_complete", "turn_complete_reason", "waiting_for_input",
          "interaction_status")


async def trace_one(client, model, cfg, y16, tail_s):
    from google.genai import types
    ev = []
    async with client.aio.live.connect(model=model, config=cfg) as s:
        t0 = time.monotonic()

        async def recv():
            while True:
                async for r in s.receive():
                    sc, t = r.server_content, round(time.monotonic() - t0, 3)
                    if not sc:
                        continue
                    e = {"t": t}
                    n = sum(len(p.inline_data.data) for p in (sc.model_turn.parts if sc.model_turn else [])
                            if p.inline_data and p.inline_data.data)
                    if n:
                        e["audio_s"] = round(n / 2 / OUT_SR, 3)
                    for f in FIELDS:
                        v = getattr(sc, f, None)
                        if v not in (None, False):
                            e[f] = str(v)
                    for f in ("output_transcription", "input_transcription", "interim_input_transcription"):
                        v = getattr(sc, f, None)
                        if v is not None and getattr(v, "text", None):
                            e[f] = v.text
                    if len(e) > 1:
                        ev.append(e)

        rt = asyncio.create_task(recv())
        n = int(CHUNK_S * IN_SR)
        silence = np.zeros(n, np.float32)
        total = len(y16) + int(tail_s * IN_SR)
        for i in range(0, total, n):
            piece = y16[i:i + n] if i < len(y16) else silence
            if len(piece) < n:
                piece = np.concatenate([piece, silence[: n - len(piece)]])
            await s.send_realtime_input(audio=types.Blob(data=pcm16(piece), mime_type=f"audio/pcm;rate={IN_SR}"))
            await asyncio.sleep(max(0.0, t0 + (i + n) / IN_SR - time.monotonic()))
        rt.cancel()
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-4-live-translate")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--only", nargs="*", default=["T1_000", "T1_001", "T1_002"])
    ap.add_argument("--tail_s", type=float, default=6.0)
    a = ap.parse_args()
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key(), http_options={"api_version": "v1beta"})
    cfg = dict(response_modalities=["AUDIO"], input_audio_transcription=types.AudioTranscriptionConfig(),
               output_audio_transcription=types.AudioTranscriptionConfig(),
               translation_config=types.TranslationConfig(target_language_code="en", echo_target_language=False))
    if a.voice:
        cfg["speech_config"] = types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=a.voice)))
    cfg = types.LiveConnectConfig(**cfg)
    out = ROOT / "logs" / "gemini_trace"
    out.mkdir(parents=True, exist_ok=True)
    for sid in a.only:
        y = audio.load(ROOT / "eval_real" / f"{sid}.wav", sr=IN_SR)
        s0, s1 = S.speech_bounds(y, IN_SR)
        ev = asyncio.run(trace_one(client, a.model, cfg, y, a.tail_s))
        (out / f"{sid}{'_' + a.voice if a.voice else ''}.json").write_text(
            json.dumps({"speech_in_s": [round(s0, 2), round(s1, 2)], "events": ev}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        flags = {f: sum(f in e for e in ev) for f in FIELDS}
        aud = sum(e.get("audio_s", 0) for e in ev)
        print(f"== {sid} 말 {s0:.2f}~{s1:.2f}초 · 메시지 {len(ev)}개 · 소리 합계 {aud:.2f}초 · 신호 {flags}", flush=True)
        for e in ev:
            if any(k in e for k in ("interrupted", "generation_complete", "turn_complete", "output_transcription")):
                print("   ", json.dumps(e, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
