"""Gemini Live Translate 측정: 내 한국어 T 녹음 10개를 실시간 속도로 흘려 넣고, 나오는 영어 음성 + 지연을 기록한다.

Gemini Live Translate = 음성을 넣으면 번역된 음성이 바로 나오는 구글 API (말하는 도중에 통역 시작).
기본 설정은 '즉석 목소리 따라 하기'(instant voice replication): 말하는 사람의 톤·속도·높이를 흉내 낸다.
→ 우리 기준(ECAPA, 0% = 가장 비슷한 남, 100% = 실제 나)으로 얼마나 '나'인지 재는 것이 이 실험의 핵심.

지연 정의 (다른 방식과 같음)
  말 시작 → 첫 소리 : 첫 오디오 조각이 도착한 시각 + 그 조각 앞쪽 무음 − 입력 파일에서 말이 시작된 시각
  말 끝  → 첫 소리 : 같은 시각 − 입력 파일에서 말이 끝난 시각   (음수 = 내가 말하는 중에 이미 영어 시작)
  · 세션 연결 시간은 빼고 잰다 (실제 앱은 연결을 미리 열어 둠). 연결 시간은 connect_ms 로 따로 기록.
  · 이 Mac ↔ 구글 서버 왕복 시간이 포함돼 있다.

API 키: 환경변수 GEMINI_API_KEY, 없으면 Mac 키체인(서비스 이름 GEMINI_API_KEY)에서 읽는다. 화면·파일에 남기지 않는다.
  키체인에 넣기:  security add-generic-password -a "$USER" -s GEMINI_API_KEY -w

실행 (Mac에서 됨, GPU 필요 없음):
  .venv/bin/python scripts/s2st_gemini_live.py                        # Gemini 4, 목소리 따라 하기
  .venv/bin/python scripts/s2st_gemini_live.py --model gemini-3.5-live-translate-preview --out out/s2st/gemini35_live
  .venv/bin/python scripts/s2st_gemini_live.py --voice Kore --out out/s2st/gemini_live_kore   # 고정 목소리 (음성 변환 입력용 비교)
  .venv/bin/python scripts/s2st_gemini_live.py --system B --out out/s2st/gemini_live_sysB       # 앱과 같은 지시문 B
  .venv/bin/python scripts/s2st_gemini_live.py --target zh --out out/s2st/gemini_live_zh         # 중국어로 통역 (12-08)
결과: out/s2st/gemini_live/T1_00x.wav + timings.json  →  python scripts/eval_s2st.py
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import audio, config
from pipeline import s2st_eval as S

IN_SR, OUT_SR = 16000, 24000
CHUNK_S = 0.1                      # 100 ms 조각 (공식 권장)


def api_key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k
    try:
        return subprocess.run(["security", "find-generic-password", "-s", "GEMINI_API_KEY", "-w"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        raise SystemExit("Gemini API 키가 없어요. 터미널에서:  security add-generic-password -a \"$USER\" -s GEMINI_API_KEY -w")


def pcm16(y: np.ndarray) -> bytes:
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


async def translate_one(client, model: str, cfg, y16: np.ndarray, tail_s: float):
    """한 문장: 연결 → 실시간 속도로 전송 → 뒤에 무음을 tail_s 초 더 보내며 출력 수집."""
    from google.genai import types
    t_conn = time.monotonic()
    async with client.aio.live.connect(model=model, config=cfg) as s:
        connect_ms = round((time.monotonic() - t_conn) * 1000)
        chunks, ko, en = [], [], []          # chunks: (도착 시각 초, 오디오 bytes)
        t0 = time.monotonic()

        async def recv():
            while True:                       # receive()는 한 턴이 끝나면 멈추므로 계속 다시 부른다
                async for r in s.receive():
                    sc, t = r.server_content, time.monotonic() - t0
                    if not sc:
                        continue
                    for p in (sc.model_turn.parts if sc.model_turn else []):
                        if p.inline_data and p.inline_data.data:
                            chunks.append((t, p.inline_data.data))
                    if sc.input_transcription and sc.input_transcription.text:
                        ko.append(sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        en.append(sc.output_transcription.text)

        rt = asyncio.create_task(recv())
        n = int(CHUNK_S * IN_SR)
        silence = np.zeros(n, np.float32)
        total = len(y16) + int(tail_s * IN_SR)
        for i in range(0, total, n):          # 실제 마이크처럼: 말 + 뒤따르는 무음을 실시간 속도로
            piece = y16[i:i + n] if i < len(y16) else silence
            if len(piece) < n:
                piece = np.concatenate([piece, silence[: n - len(piece)]])
            await s.send_realtime_input(audio=types.Blob(data=pcm16(piece), mime_type=f"audio/pcm;rate={IN_SR}"))
            await asyncio.sleep(max(0.0, t0 + (i + n) / IN_SR - time.monotonic()))
        rt.cancel()
    return chunks, "".join(ko).strip(), "".join(en).strip(), connect_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemini-4-live-translate")
    ap.add_argument("--voice", default=None, help="고정 목소리 이름 (예: Kore). 비우면 내 목소리 따라 하기(기본)")
    ap.add_argument("--real_dir", default=str(config.ROOT / "eval_real"))
    ap.add_argument("--out", default=str(config.ROOT / "out" / "s2st" / "gemini_live"))
    ap.add_argument("--tail_s", type=float, default=7.0, help="말이 끝난 뒤 무음을 더 보내며 기다리는 시간 (끝 신호가 없음)")
    ap.add_argument("--only", nargs="*", help="일부 문장만 (예: T1_000 T1_004)")
    ap.add_argument("--target", default="en", help="통역 목표 언어 코드 (en 영어 · zh 중국어 등)")
    ap.add_argument("--system", default=None, help="Gemini 에게 줄 지시문. B = 앱에 들어간 지시문 B (pipeline.live_translate.SYSTEM_B)")
    a = ap.parse_args()

    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key(), http_options={"api_version": "v1beta"})
    cfg = dict(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        translation_config=types.TranslationConfig(target_language_code=a.target, echo_target_language=False),
    )
    if a.voice:
        cfg["speech_config"] = types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=a.voice)))
    if a.system == "B":
        from pipeline.live_translate import SYSTEM_B
        a.system = SYSTEM_B
    if a.system:
        cfg["system_instruction"] = types.Content(parts=[types.Part(text=a.system)])
    cfg = types.LiveConnectConfig(**cfg)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tim_path = out / "timings.json"
    tim = json.loads(tim_path.read_text(encoding="utf-8")) if tim_path.exists() else {}
    for it in S.ko_items():
        if a.only and it["id"] not in a.only:
            continue
        y = audio.load(Path(a.real_dir) / f"{it['id']}.wav", sr=IN_SR)
        s0, s1 = S.speech_bounds(y, IN_SR)
        chunks, ko, en, connect_ms = asyncio.run(translate_one(client, a.model, cfg, y, a.tail_s))
        if not chunks:
            print(it["id"], "영어 음성이 안 나왔어요", "| 인식:", ko, flush=True)
            tim[it["id"]] = {"text_in": ko, "text_out": en, "error": "no audio", "connect_ms": connect_ms}
            continue
        wav = np.frombuffer(b"".join(c for _, c in chunks), "<i2").astype(np.float32) / 32768
        sf.write(out / f"{it['id']}.wav", wav, OUT_SR)
        lead, _ = S.speech_bounds(wav, OUT_SR)          # 첫 조각 앞쪽 무음
        t_sound = chunks[0][0] + lead
        tim[it["id"]] = {
            "lag_start_ms": round((t_sound - s0) * 1000), "lag_end_ms": round((t_sound - s1) * 1000),
            "first_chunk_s": round(chunks[0][0], 3), "lead_silence_s": round(lead, 3),
            "speech_in_s": [round(s0, 3), round(s1, 3)], "out_dur_s": round(len(wav) / OUT_SR, 2),
            "n_chunks": len(chunks), "connect_ms": connect_ms, "model": a.model, "voice": a.voice or "replicate", "system": a.system,
            "target": a.target,
            "text_in": ko, "text_out": en,
        }
        print(f"{it['id']} 말 끝→첫 소리 {tim[it['id']]['lag_end_ms']:+d} ms · 말 시작→ {tim[it['id']]['lag_start_ms']} ms"
              f" | {ko} → {en}", flush=True)
        tim_path.write_text(json.dumps(tim, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out)


if __name__ == "__main__":
    main()
