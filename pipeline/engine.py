"""엔드투엔드 파이프라인: 한국어 발화 1개 → 내 목소리 영어 음성.

  음성 ─▶ STT ─▶ 운율 특징 ─▶ 감정 ─▶ 번역 ─▶ 감정 융합 ─▶ XTTS(프로필 주입) ─▶ 운율 보정 ─▶ 출력

두 가지 모드
  - process()        : 전체 합성 후 폐루프 보정(피치·말 속도 재측정) → 품질 우선, 평가/CLI용
  - process_stream() : 합성되는 대로 청크 단위로 내보냄 → 첫 소리까지 지연 최소화, 실시간용
                       (전체 길이를 몰라도 되는 처리만: 감정 latent 혼합 + 보정된 speed + 게인)
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import config, emotion, metrics, stt, translate, tts
from . import prosody as P
from .profile import Profile

CTX_N = 4             # 감정 판단에 같이 넘기는 바로 앞의 말 개수
CTX_GAP_S = 180.0     # 이보다 오래 말이 없으면 새 대화로 보고 문맥을 비움


class _Lap:
    def __init__(self):
        self.t = {}
        self.t0 = self.start = time.perf_counter()

    def __call__(self, k):
        now = time.perf_counter()
        self.t[k] = round((now - self.t0) * 1000)
        self.t0 = now

    def since_start(self):
        return round((time.perf_counter() - self.start) * 1000)


class Engine:
    def __init__(self):
        self._profiles: dict[str, Profile] = {}
        self._ctx: dict[str, list[tuple[float, str]]] = {}   # 목소리 이름 → [(시각, 한국어 문장)] 최근 대화

    def context(self, name: str) -> list[str]:
        now = time.time()
        h = [(t, x) for t, x in self._ctx.get(name, []) if now - t < CTX_GAP_S]   # 오래된 말은 문맥에서 뺌
        self._ctx[name] = h
        return [x for _, x in h]

    def remember(self, name: str, text: str) -> None:
        self._ctx.setdefault(name, []).append((time.time(), text))
        self._ctx[name] = self._ctx[name][-CTX_N:]

    def warmup(self):
        """서버 시작 때 한 번: 모델 로드 + 첫 호출 때만 느린 부분(JIT 컴파일 등)을 미리 실행."""
        import librosa
        stt.load()
        tts.load()
        y = (0.1 * np.sin(2 * np.pi * 150 * np.arange(16000) / 16000)).astype(np.float32)
        P.extract(y, text="가나다")
        librosa.effects.pitch_shift(y, sr=16000, n_steps=1.0)
        librosa.effects.time_stretch(y, rate=1.1)
        if config.EMOTION_BACKEND in ("emotion2vec", "hybrid"):
            try:
                emotion.from_emotion2vec(y)
            except Exception as e:
                print("[warmup] emotion2vec 로드 실패 (규칙 기반 사용):", e)
        try:
            translate.load_local()
            translate._local_translate("안녕하세요")
        except Exception as e:
            print("[warmup] 로컬 번역 모델 로드 실패 (Gemini만 사용):", e)
        if config.TRANSLATOR == "gemini":  # 라이브러리 로딩·서버 연결을 미리 (첫 요청이 8초 걸리던 문제)
            budget = config.GEMINI_TIMEOUT_MS
            config.GEMINI_TIMEOUT_MS = 15000  # 첫 연결은 느리므로 예열 때만 넉넉히 (3초면 시간 초과)
            try:
                for _ in range(2):
                    translate.translate("안녕하세요")
            finally:
                config.GEMINI_TIMEOUT_MS = budget
                translate._gemini_down_until = 0.0  # 예열 실패로 생긴 '로컬만 쓰기' 대기 시간 해제
            print("[warmup] 번역 엔진:", translate.last_engine)
        try:  # TTS 첫 합성도 느리므로, 등록된 프로필이 있으면 짧게 한 번
            from .profile import list_profiles
            ps = list_profiles()
            if ps:
                pr = self.profile(ps[0]["name"])
                tts.synthesize("Hi.", pr.latents["neutral"], pr.speaker_embedding)
                for _ in tts.stream("Hello there.", pr.latents["neutral"], pr.speaker_embedding):
                    pass
        except Exception as e:
            print("[warmup] TTS 예열 건너뜀:", e)

    def profile(self, name: str) -> Profile:
        if name not in self._profiles:
            p = Profile(name)
            cur = os.path.basename(config.XTTS_FT) if config.XTTS_FT else None
            if p.xtts_ft != cur:
                print(f"[engine] 주의: 프로필 '{name}'은 {p.xtts_ft or '기본 XTTS'}로 만든 것인데 "
                      f"지금 서버 모델은 {cur or '기본 XTTS'} → 목소리가 덜 비슷할 수 있어요")
            self._profiles[name] = p
        return self._profiles[name]

    def reload(self, name: str):
        self._profiles.pop(name, None)

    # ---------- 공통 앞단: 인식 → 특징 → 감정 → 번역 ----------
    def _front(self, y, prof, lap, emotion_override):
        text = stt.transcribe(y)
        lap("stt_ms")
        if not text:
            return None
        pros = P.extract(y, text=text)
        # 기본(시험용) 목소리의 기준선은 그 목소리 주인 것 → 말하는 사람과 비교하면 음높이·크기 차이가 감정으로 읽힘.
        # 그래서 운율 변화는 0(평소)으로 두고 감정은 목소리 모델 + 문장·문맥으로만 판단한다.
        d = P.delta(pros, pros.to_dict() if getattr(prof, "preset", False) else prof.baseline)
        ac_scores = emotion.classify(y, d)
        lap("prosody_ms")
        ctx = self.context(prof.name)
        tr = translate.translate(text, emotion=emotion.top(ac_scores)[0], context=ctx)
        lap("translate_ms")
        self.remember(prof.name, text)
        # 감정: 문장·문맥 점수(LLM, 없으면 감정 단어)에 큰 비중 (emotion.fuse 설명 참고)
        txt_scores = tr.get("text_scores") or emotion.text_cues(text, ctx)
        scores = emotion.fuse(ac_scores, tr["text_emotion"], text_scores=txt_scores)
        if emotion_override in config.EMOTIONS:
            scores = {k: 1.0 if k == emotion_override else 0.0 for k in config.EMOTIONS}
        emo, conf = emotion.top(scores)
        return {
            "text": text, "translation": tr["translation"], "tts_text": tts.prepare_text(tr["translation"]),
            "translator": translate.last_engine,
            "emotion": emo, "confidence": round(conf, 3), "scores": scores,
            "acoustic_scores": ac_scores, "text_emotion": tr["text_emotion"],
            "text_scores": txt_scores, "text_weight": emotion.text_weight(txt_scores) if txt_scores else 0.0,
            "context_n": len(ctx),
            "prosody": pros.to_dict(), "delta": d,
        }

    def _plan(self, prof, res, emotion_transfer):
        """합성 조건 결정: 감정 latent 혼합 + 목표 영어 말 속도 → XTTS speed."""
        d = res["delta"]
        if emotion_transfer:
            gpt = tts.mix_latents(prof.latents, res["scores"])
        else:  # 비교용(ablation): 평온한 프로필만, 운율 전이 없음
            gpt = prof.latents["neutral"]
        target = tts.target_en_rate(d["rate"], transfer=emotion_transfer)
        speed = tts.speed_for(target, prof.en_baseline)
        return gpt, target, speed

    # ---------- 품질 우선 (전체 합성 + 폐루프 보정) ----------
    def process(self, y: np.ndarray, profile_name: str, *, emotion_transfer: bool = True,
                emotion_override: str | None = None, evaluate: bool = False) -> dict:
        prof = self.profile(profile_name)
        lap = _Lap()
        res = self._front(y, prof, lap, emotion_override)
        if res is None:
            return {"empty": True, "timings": lap.t}
        gpt, target, speed = self._plan(prof, res, emotion_transfer)
        wav = tts.synthesize(res["tts_text"], gpt, prof.speaker_embedding, speed=speed)
        lap("tts_ms")
        wav, got_rate = tts.match_rate(wav, res["tts_text"], target)
        d = res["delta"]
        if emotion_transfer:
            wav, adj = tts.apply_prosody(wav, d["pitch_st"], prof.en_baseline, d["energy_db"])
        else:
            wav, adj = tts.apply_prosody(wav, 0.0, None, 0.0)
        adj.update(speed=round(speed, 2), target_rate=round(target, 2), xtts_rate=got_rate)
        lap("post_ms")
        lap.t["total_ms"] = lap.since_start()
        lap.t["first_audio_ms"] = lap.t["total_ms"]
        res.update(adjust=adj, emotion_transfer=emotion_transfer, timings=lap.t, stream=False)
        if evaluate:  # 평가용 (지연 시간에는 포함하지 않음)
            res["speaker_similarity"] = round(metrics.speaker_similarity(wav, prof.speaker_embedding), 3)
            oe = metrics.output_emotion(wav, res["tts_text"], prof.en_baseline)
            res["out_emotion"] = emotion.top(oe)[0] if oe else None
        res["wav"] = wav
        return res

    # ---------- 실시간 우선 (스트리밍) ----------
    def process_stream(self, y: np.ndarray, profile_name: str, *, emotion_transfer: bool = True,
                       emotion_override: str | None = None):
        """("meta", dict) → ("audio", chunk) … → ("done", dict) 순서로 내보내는 제너레이터."""
        prof = self.profile(profile_name)
        lap = _Lap()
        res = self._front(y, prof, lap, emotion_override)
        if res is None:
            yield "done", {"empty": True, "timings": lap.t}
            return
        gpt, target, speed = self._plan(prof, res, emotion_transfer)
        res.update(adjust={"speed": round(speed, 2), "target_rate": round(target, 2),
                           "pitch_shift_st": 0.0, "gain_db": round(float(np.clip(0.5 * res["delta"]["energy_db"], -6, 6)), 2)},
                   emotion_transfer=emotion_transfer, stream=True, timings=lap.t)
        yield "meta", res  # 번역 결과를 소리보다 먼저 화면에 표시
        energy = res["delta"]["energy_db"] if emotion_transfer else 0.0
        first = None
        for chunk in tts.stream(res["tts_text"], gpt, prof.speaker_embedding, speed=speed):
            if first is None:
                first = lap.since_start()
            yield "audio", tts.gain_only(chunk, energy, prof.stream_gain)
        lap("tts_ms")
        lap.t["first_audio_ms"] = first
        lap.t["total_ms"] = lap.since_start()
        yield "done", {"timings": lap.t}
