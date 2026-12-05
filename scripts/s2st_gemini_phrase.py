"""Gemini Live Translate 에 한국어를 '구절 단위'로 모아 보내는 시험.

목적: 문장 첫머리 버벅임(동사를 기다리며 말을 늘이는 것)이 사라지는지, 대신 얼마나 늦어지는지 본다.

  .venv/bin/python scripts/s2st_gemini_phrase.py --mode phrase --voice Kore --system "..." --out out/s2st/gphr/phrase_B_r1

mode
  realtime : 지금처럼 마이크 소리를 실시간으로 그대로 보냄 (비교 기준)
  sentence : 문장 끝까지 모아 두었다가 한꺼번에 보냄 (말 끝 뒤 0.3초 무음을 확인한 시점)
  phrase   : '-서, -면, -고, -면서, -더니, -는데, -니까, -지만'으로 끝나는 말이 들리면 거기까지 한꺼번에 보냄
             (단어 끝 + 0.3초 = 실시간 받아쓰기가 알아채는 시점으로 가정). 나머지는 문장 끝에서 보냄.
             '-고 있다'처럼 뒤에 '있'이 오는 '-고'는 경계로 보지 않음.
모아 두는 동안에는 무음을 실시간으로 보낸다. Gemini 입장에서는 '말하다 잠깐 쉰 사람'처럼 보인다.
구절 경계: logs/gemini_phrase/ko_words.json (Pod Whisper 로 미리 뽑은 한국어 단어와 시각. 글자와 숫자만)
결과: <out>/T1_00x.wav = 실제로 들리는 시간축 (0초 = 한국어 녹음 시작. 조각이 늦게 오면 그만큼 비어 있음)
      <out>/timings.json (첫소리, 말 끝, 영어 안의 가장 긴 쉼, 보낸 구절, 받아쓴 영어)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import audio, config  # noqa: E402
from pipeline import s2st_eval as S  # noqa: E402
from s2st_gemini_live import CHUNK_S, IN_SR, OUT_SR, api_key, pcm16  # noqa: E402

DETECT_S = 0.3      # 연결어미를 알아채는 데 걸리는 시간 (실시간 받아쓰기 가정)
END_WAIT_S = 0.3    # 말이 끝났다고 판단하는 무음 길이
ENDINGS = ("면서", "더니", "는데", "니까", "지만", "서", "면", "고")


def boundaries(words: list, mode: str, s1: float) -> list[tuple[float, float]]:
    """[(보낼 시각, 어디까지 보낼지 초)] — 마지막은 문장 끝."""
    cuts = []
    if mode == "phrase":
        for i, (w, _, e) in enumerate(words[:-1]):
            w = re.sub(r"[^가-힣]", "", w)
            nxt = re.sub(r"[^가-힣]", "", words[i + 1][0])
            if w.endswith(ENDINGS) and not (w.endswith("고") and nxt.startswith("있")):
                cuts.append((e + DETECT_S, e))
    cuts.append((s1 + END_WAIT_S, s1 + END_WAIT_S))
    return cuts


async def run_one(client, model, cfg, y16, mode, cuts, tail_s):
    from google.genai import types
    async with client.aio.live.connect(model=model, config=cfg) as s:
        chunks, en = [], []
        t0 = time.monotonic()

        async def recv():
            while True:
                async for r in s.receive():
                    sc, t = r.server_content, time.monotonic() - t0
                    if not sc:
                        continue
                    for p in (sc.model_turn.parts if sc.model_turn else []):
                        if p.inline_data and p.inline_data.data:
                            chunks.append((t, p.inline_data.data))
                    if sc.output_transcription and sc.output_transcription.text:
                        en.append(sc.output_transcription.text)

        async def send(y):
            await s.send_realtime_input(audio=types.Blob(data=pcm16(y), mime_type=f"audio/pcm;rate={IN_SR}"))

        rt = asyncio.create_task(recv())
        n = int(CHUNK_S * IN_SR)
        silence = np.zeros(n, np.float32)
        total = len(y16) + int(tail_s * IN_SR)
        sent, todo, log = 0, list(cuts), []
        for i in range(0, total, n):
            now = time.monotonic() - t0
            if mode == "realtime":
                piece = y16[i:i + n] if i < len(y16) else silence
                await send(np.pad(piece, (0, n - len(piece))))
            else:
                if todo and now >= todo[0][0]:
                    upto = min(len(y16), int(todo.pop(0)[1] * IN_SR))
                    log.append([round(now, 2), round(sent / IN_SR, 2), round(upto / IN_SR, 2)])
                    for j in range(sent, upto, n):          # 모아 둔 구절을 한꺼번에 (실시간보다 약 10배 빠르게)
                        seg = y16[j:min(j + n, upto)]
                        await send(np.pad(seg, (0, n - len(seg))))
                        await asyncio.sleep(0.01)
                    sent = upto
                await send(silence)
            await asyncio.sleep(max(0.0, t0 + (i + n) / IN_SR - time.monotonic()))
        rt.cancel()
    return chunks, "".join(en).strip(), log


def timeline(chunks) -> np.ndarray:
    """조각이 도착한 시각에 맞춰 이어 붙임 (앞 조각이 끝나기 전에 오면 바로 뒤에)."""
    t_play, parts = 0.0, []
    for t, data in chunks:
        y = np.frombuffer(data, "<i2").astype(np.float32) / 32768
        st = max(t, t_play)
        parts.append((st, y))
        t_play = st + len(y) / OUT_SR
    out = np.zeros(int((t_play + 0.3) * OUT_SR), np.float32)
    for st, y in parts:
        k = int(st * OUT_SR)
        out[k:k + len(y)] += y[: len(out) - k]
    return out


def longest_pause(y, sr, a, b, thr_db=-45.0, hop=0.02):
    n = int(hop * sr)
    seg = y[int(a * sr):int(b * sr)]
    fr = seg[: len(seg) // n * n].reshape(-1, n)
    quiet = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9) < thr_db
    best = run = 0
    for q in quiet:
        run = run + 1 if q else 0
        best = max(best, run)
    return round(best * hop, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["realtime", "sentence", "phrase"], required=True)
    ap.add_argument("--model", default="gemini-4-live-translate")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--words", default=str(ROOT / "logs" / "gemini_phrase" / "ko_words.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tail_s", type=float, default=7.0)
    a = ap.parse_args()
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key(), http_options={"api_version": "v1beta"})
    cfg = dict(response_modalities=["AUDIO"], output_audio_transcription=types.AudioTranscriptionConfig(),
               translation_config=types.TranslationConfig(target_language_code="en", echo_target_language=False))
    if a.voice:
        cfg["speech_config"] = types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=a.voice)))
    if a.system:
        cfg["system_instruction"] = types.Content(parts=[types.Part(text=a.system)])
    cfg = types.LiveConnectConfig(**cfg)
    words = json.loads(Path(a.words).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tim = {}
    for it in S.ko_items():
        sid = it["id"]
        if a.only and sid not in a.only:
            continue
        y = audio.load(Path(config.ROOT) / "eval_real" / f"{sid}.wav", sr=IN_SR)
        s0, s1 = S.speech_bounds(y, IN_SR)
        cuts = boundaries(words[sid], a.mode, s1)
        chunks, en, log = asyncio.run(run_one(client, a.model, cfg, y, a.mode, cuts, a.tail_s))
        if not chunks:
            tim[sid] = {"error": "no audio", "sent": log}
            print(sid, "영어 소리가 안 나옴", flush=True)
            continue
        w = timeline(chunks)
        sf.write(out / f"{sid}.wav", w, OUT_SR)
        f0, f1 = S.speech_bounds(w, OUT_SR)
        tim[sid] = {"mode": a.mode, "speech_in_s": [round(s0, 2), round(s1, 2)],
                    "first_sound_s": round(f0, 2), "last_sound_s": round(f1, 2),
                    "lag_start_ms": round((f0 - s0) * 1000), "lag_end_ms": round((f0 - s1) * 1000),
                    "finish_after_end_ms": round((f1 - s1) * 1000), "longest_pause_s": longest_pause(w, OUT_SR, f0, f1),
                    "sent": log, "text_out": en, "ref_en": it.get("ref_en"),
                    "chrf": S.chrf(en, it["ref_en"]) if it.get("ref_en") else None,
                    "voice": a.voice or "replicate", "system": a.system}
        r = tim[sid]
        print(f"{sid} [{a.mode}] 말 끝→첫소리 {r['lag_end_ms']:+d}ms · 영어 끝 {r['finish_after_end_ms']:+d}ms"
              f" · 가장 긴 쉼 {r['longest_pause_s']}s · 구절 {len(log)} | {en}", flush=True)
        (out / "timings.json").write_text(json.dumps(tim, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out, flush=True)


if __name__ == "__main__":
    main()
