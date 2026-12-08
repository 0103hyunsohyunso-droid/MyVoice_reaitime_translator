"""Gemini Live Translate 실시간 세션 (실시간 번역기 B 경로의 '통역' 부분).

한 사용자 연결 = Gemini 세션 하나. 마이크 소리(16 kHz)를 100 ms 조각으로 계속 보내면,
Gemini 가 듣는 도중에 영어 소리(24 kHz) 조각과 자막(한국어 인식 · 영어 번역)을 돌려준다.

    async with LiveTranslator() as lt:
        asyncio.create_task(feed_mic(lt))          # await lt.send(pcm16_16k_bytes)
        async for kind, val in lt.events():        # ("audio", 24k PCM16 bytes) / ("ko", 글자) / ("en", 글자) / ("src", 말한 언어 코드)
            ...

API 키: 환경변수 GEMINI_API_KEY → 없으면 Mac 키체인(서비스 이름 GEMINI_API_KEY). 화면·파일에 남기지 않는다.
측정 스크립트 scripts/s2st_gemini_live.py 와 같은 설정에 지시문 B(SYSTEM_B, 버벅임 줄이기)를 더해 쓴다. 측정 스크립트에서는 --system 으로 같은 글을 넣는다.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
from typing import AsyncIterator

IN_SR, OUT_SR = 16000, 24000
DEFAULT_MODEL = os.getenv("MYVOICE_LIVE_MODEL", "gemini-4-live-translate")

# 지시문 B: 문장 첫머리 버벅임('This p-problem')을 줄인다. 버벅임은 Gemini 가 한국어 동사를 기다리며 말을 늘여서 생긴다.
# 2026-12-05 시험 (Kore, 20문장): 버벅인 문장 약 11 → 약 10, 지연·번역 점수는 그대로. 사용자가 귀로 듣고 채택.
# 한국어 → 영어에서만 시험했으므로 target 이 "en" 일 때만 붙인다.
# 바꾸려면 환경변수 MYVOICE_LIVE_SYSTEM="...", 끄려면 MYVOICE_LIVE_SYSTEM="" (빈 값).
SYSTEM_B = ("You are a simultaneous interpreter from Korean to English. Korean puts the verb at the end of the sentence, "
            "so do not start speaking until you have heard enough to say the whole first clause fluently. "
            "Never stretch, elongate, or stutter on words. Speak at a natural, even pace.")
SYSTEM = os.getenv("MYVOICE_LIVE_SYSTEM", SYSTEM_B)


def api_key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k
    try:
        return subprocess.run(["security", "find-generic-password", "-s", "GEMINI_API_KEY", "-w"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        raise RuntimeError("Gemini API 키가 없어요 (환경변수 GEMINI_API_KEY 또는 Mac 키체인)")


def live_config(target: str = "en", voice: str | None = None, system: str | None = SYSTEM):
    from google.genai import types
    cfg = dict(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        translation_config=types.TranslationConfig(target_language_code=target, echo_target_language=False),
    )
    if voice:   # 고정 목소리 (비우면 말하는 사람 목소리 따라 하기 = 측정 때와 같은 기본값)
        cfg["speech_config"] = types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)))
    if system and (target == "en" or system is not SYSTEM):   # 기본 지시문 B 는 한→영 전용, 따로 넘긴 지시문은 모든 언어
        cfg["system_instruction"] = types.Content(parts=[types.Part(text=system)])
    return types.LiveConnectConfig(**cfg)


class LiveTranslator:
    """Gemini Live Translate 세션 하나. async with 로 열고 닫는다."""

    def __init__(self, model: str = DEFAULT_MODEL, target: str = "en", voice: str | None = None, system: str | None = SYSTEM):
        self.model, self.target, self.voice, self.system = model, target, voice, system
        self._cm = self._s = None
        self._q: asyncio.Queue = asyncio.Queue()
        self._src = None                        # 마지막으로 알린 말한 언어 코드
        self._rx: asyncio.Task | None = None

    async def __aenter__(self) -> "LiveTranslator":
        from google import genai
        client = genai.Client(api_key=api_key(), http_options={"api_version": "v1beta"})
        self._cm = client.aio.live.connect(model=self.model, config=live_config(self.target, self.voice, self.system))
        self._s = await self._cm.__aenter__()
        self._rx = asyncio.create_task(self._recv())
        return self

    async def __aexit__(self, *exc):
        if self._rx:
            self._rx.cancel()
        if self._cm:
            await self._cm.__aexit__(*exc)
        self._q.put_nowait(("closed", None))

    async def send(self, pcm16: bytes) -> None:
        """마이크 소리 한 조각 (16 kHz, mono, Int16 little-endian)."""
        from google.genai import types
        await self._s.send_realtime_input(audio=types.Blob(data=pcm16, mime_type=f"audio/pcm;rate={IN_SR}"))

    async def _recv(self):
        try:
            while True:                       # receive() 는 한 턴이 끝나면 멈추므로 계속 다시 부른다
                async for r in self._s.receive():
                    sc = r.server_content
                    if not sc:
                        continue
                    for p in (sc.model_turn.parts if sc.model_turn else []):
                        if p.inline_data and p.inline_data.data:
                            self._q.put_nowait(("audio", p.inline_data.data))
                    if sc.input_transcription and sc.input_transcription.text:
                        # Gemini 가 알아낸 말한 언어 (ko · en · ja …, 12-08 확인). 바뀔 때만 알림
                        code = sc.input_transcription.language_code
                        if code and code != self._src:
                            self._src = code
                            self._q.put_nowait(("src", code))
                        self._q.put_nowait(("ko", sc.input_transcription.text))
                    if sc.output_transcription and sc.output_transcription.text:
                        self._q.put_nowait(("en", sc.output_transcription.text))
        except asyncio.CancelledError:
            raise
        except Exception as e:                # 연결 끊김 등 → 이벤트로 알림
            self._q.put_nowait(("error", repr(e)))

    async def events(self) -> AsyncIterator[tuple[str, object]]:
        while True:
            kind, val = await self._q.get()
            if kind == "closed":
                return
            yield kind, val
