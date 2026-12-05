"""번역 (LLM API). LLM 이 '문장 뜻 + 앞서 한 말'로 감정을 먼저 판단하고, 그 말투로 번역한다.

반환: {"translation": str, "text_emotion": str, "text_scores": {감정: 확률} 또는 None}
  text_scores 는 LLM이 '문장 뜻 + 앞서 한 말(context)'에서 읽은 감정 점수 → emotion.fuse()에서 음성 감정과 합친다.
  (2026-12-05 사용자 요청: 감정은 목소리보다 문장·문맥에 훨씬 더 무게를 둔다. 같은 호출이라 지연은 그대로)
  목소리 감정 힌트는 프롬프트에 넣지 않는다 (12-05 사용자 요청). 예전에는 "목소리가 ○○하게 들림"을 같이 넣고
  '문장 판단 때는 무시하라'고 했지만, 같은 문장에 힌트만 바꾸면 35개 중 5개에서 문장 판단이 힌트를 따라갔다
  → 약한 목소리 판단(이 사람은 평온을 슬픔으로 읽음)이 문장 점수에 한 번 더 섞임.
"""
from __future__ import annotations

import json
import os
import time

from . import config

LANG_NAME = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese",
             "es": "Spanish", "fr": "French", "de": "German"}

PROMPT = """You are a real-time speech interpreter for a {src} speaker.
First, judge the speaker's emotion from the MEANING of the utterance in the context of what they said just before.
  Use the context: a plain sentence can be sad or angry because of what came before
  (e.g. "it's fine" right after "my dog died" is sad).
  Give probabilities over {emotions} that sum to 1. Use "neutral" only when the words and context carry no emotion.
Then translate the utterance into natural, spoken {tgt}, in the tone of the emotion you judged:
- Keep it conversational, as the speaker would actually say it out loud. Keep length similar.
- Reflect the tone with word choice and punctuation (e.g. "!" for excitement, laughter like "haha" if present).
- Keep names as-is; romanize Korean names as one word without hyphens (e.g. Hyunseo, Juhong).
- Do NOT use ellipses ("...") or filler; write it so it flows when read aloud.
Return JSON only, emotion first: {{"text_scores": {{{score_keys}}}, "translation": "..."}}
{context}
Utterance: {text}"""

_client = None


def _prompt(text, emotion=None, src=config.SRC_LANG, tgt=config.TGT_LANG, context=None):
    """emotion(목소리 감정)은 받기만 하고 프롬프트에 넣지 않는다 (위 설명). 예전 호출과 맞추려고 인자만 남김."""
    ctx = ""
    if context:
        ctx = "\nWhat the same speaker said just before (oldest first):\n" + "\n".join(f"- {c}" for c in context) + "\n"
    return PROMPT.format(src=LANG_NAME.get(src, src), tgt=LANG_NAME.get(tgt, tgt),
                         emotions=", ".join(config.EMOTIONS), score_keys=", ".join(f'"{k}": 0.0' for k in config.EMOTIONS),
                         context=ctx, text=text)


def _scores(d) -> dict | None:
    """LLM 이 준 감정 점수 → 4개 감정 확률 (합 1). 이상하면 None."""
    if not isinstance(d, dict):
        return None
    try:
        s = {k: max(0.0, float(d.get(k, 0.0))) for k in config.EMOTIONS}
    except (TypeError, ValueError):
        return None
    t = sum(s.values())
    return {k: round(v / t, 3) for k, v in s.items()} if t > 0 else None


def _parse(raw: str, text: str) -> dict:
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        d = json.loads(raw)
        sc = _scores(d.get("text_scores"))
        lab = str(d.get("text_emotion", "")).strip().lower() or (max(sc, key=sc.get) if sc else None)
        return {"translation": str(d.get("translation", "")).strip(), "text_emotion": lab, "text_scores": sc}
    except Exception:
        return {"translation": raw or text, "text_emotion": None, "text_scores": None}


# 12-05: 'gemini-flash-lite-latest' 같은 별명은 v1beta 에만 있다 (v1 로 부르면 404 → 늘 로컬 번역 → 문장 감정이 빠짐).
# 그래서 v1beta 로 부르고, 별명이 사라져도 되게 이름이 정해진 모델을 뒤에 둔다.
GEMINI_FALLBACKS = ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]
_good_model = None
_good = None         # (모델, 설정 번호) — 마지막으로 성공한 조합
_pool = None
_gemini_down_until = 0.0
_local = None
last_engine = None   # 마지막 번역에 실제로 쓰인 엔진 (화면 표시용)


def load_local():
    """GPU 로컬 번역 모델 (인터넷·외부 서버 없이 동작하는 대비책)."""
    global _local
    if _local is None:
        from transformers import MarianMTModel, MarianTokenizer
        tok = MarianTokenizer.from_pretrained(config.LOCAL_MT_MODEL)
        model = MarianMTModel.from_pretrained(config.LOCAL_MT_MODEL).to(config.device()).eval()
        _local = (tok, model)
    return _local


def _local_translate(text: str) -> str:
    import torch
    tok, model = load_local()
    batch = tok([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**batch, num_beams=2, max_new_tokens=256)
    return tok.decode(out[0], skip_special_tokens=True)


def _gemini_configs(types) -> list:
    """추론(thinking)을 최소로 하는 설정 후보. 모델·SDK 버전마다 지원 방식이 달라 차례로 시도한다.
    (2026-11: flash-lite-latest 는 thinking_budget=0 을 거부하고 thinking_level="minimal" 은 받음)"""
    kw = dict(response_mime_type="application/json", temperature=0.3)
    out = []
    try:
        out.append(types.GenerateContentConfig(**kw, thinking_config=types.ThinkingConfig(thinking_level="minimal")))
    except Exception:  # thinking_level 이 없는 옛 SDK
        out.append(types.GenerateContentConfig(**kw, thinking_config=types.ThinkingConfig(thinking_budget=0)))
    out.append(types.GenerateContentConfig(**kw))  # 모델 기본값
    return out


def _gemini(prompt: str) -> str:
    """Gemini 호출. 전체 대기 예산은 GEMINI_TIMEOUT_MS(기본 3초) — 넘기면 포기하고 예외.
    API가 서버 대기 시간을 10초 미만으로 못 정하게 해서(400 'Minimum allowed deadline is 10s'),
    HTTP 타임아웃은 10초로 두고 3초 제한은 여기서(스레드 + result(timeout)) 직접 건다."""
    global _client, _good, _good_model, _pool
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeout
    from google import genai
    from google.genai import types
    if _client is None:
        http_ms = max(10000, config.GEMINI_TIMEOUT_MS)
        try:  # 자동 재시도 끄기 (재시도가 지연의 주범)
            opts = types.HttpOptions(timeout=http_ms, api_version="v1beta", retry_options=types.HttpRetryOptions(attempts=1))
        except Exception:
            opts = types.HttpOptions(timeout=http_ms, api_version="v1beta")
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=opts)
        _pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gemini")
    cfgs = _gemini_configs(types)
    order = list(dict.fromkeys(m for m in [_good_model, config.GEMINI_MODEL, *GEMINI_FALLBACKS] if m))
    deadline = time.perf_counter() + config.GEMINI_TIMEOUT_MS / 1000
    last = None
    for model in order:
        idxs = list(range(len(cfgs)))
        if _good and _good[0] == model:  # 지난번에 통한 설정부터
            idxs.remove(_good[1])
            idxs.insert(0, _good[1])
        for i in idxs:
            left = deadline - time.perf_counter()
            if left <= 0:
                raise RuntimeError(f"Gemini {config.GEMINI_TIMEOUT_MS}ms 안에 응답 없음 (마지막 오류: {last})")
            fut = _pool.submit(_client.models.generate_content, model=model, contents=prompt, config=cfgs[i])
            try:
                r = fut.result(timeout=left)
            except FutureTimeout:
                raise RuntimeError(f"Gemini {config.GEMINI_TIMEOUT_MS}ms 초과 ({model})")
            except Exception as e:
                last = e
                if getattr(e, "code", None) == 400:
                    continue  # 이 추론 설정을 지원 안 하는 모델 → 다음 설정으로
                break         # 503·504 등 → 다음 모델로
            _good, _good_model = (model, i), model
            return r.text
        print(f"[translate] {model} 실패:", str(last)[:200])
    raise RuntimeError(f"Gemini 응답 없음: {last}")


def _openai(prompt: str) -> str:
    global _client
    from openai import OpenAI
    if _client is None:
        _client = OpenAI()
    r = _client.chat.completions.create(
        model=config.OPENAI_MODEL, temperature=0.3,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return r.choices[0].message.content


def translate(text: str, emotion: str = "neutral",
              src: str = config.SRC_LANG, tgt: str = config.TGT_LANG, context: list[str] | None = None) -> dict:
    """1순위 Gemini(문장·문맥으로 감정 판단 + 그 말투로 번역) → 3초 안에 답이 없으면 GPU 로컬 번역.
    Gemini가 실패하면 GEMINI_COOLDOWN_S 동안은 기다리지 않고 바로 로컬로 간다.
    context = 같은 사람이 바로 앞에 한 말들 (오래된 것부터). 감정 판단에만 쓴다.
    emotion(목소리 감정)은 더는 Gemini 에 넘기지 않는다 (모듈 설명 참고). 예전 호출과 맞추려고 인자만 남김."""
    global _gemini_down_until, last_engine
    none = {"text_emotion": None, "text_scores": None}
    if not text.strip():
        return {"translation": "", **none}
    if config.TRANSLATOR == "echo":  # 테스트용: 번역 없이 그대로
        return {"translation": text, **none}
    if config.TRANSLATOR == "local":
        last_engine = "local"
        return {"translation": _local_translate(text), **none}
    p = _prompt(text, emotion, src, tgt, context)
    if config.TRANSLATOR == "openai":
        last_engine = "openai"
        return _parse(_openai(p), text)
    if time.time() >= _gemini_down_until:
        try:
            out = _parse(_gemini(p), text)
            last_engine = _good_model
            return out
        except Exception as e:
            print("[translate] Gemini 실패 → 로컬 번역 사용:", str(e)[:200])
            _gemini_down_until = time.time() + config.GEMINI_COOLDOWN_S
    last_engine = "local"
    return {"translation": _local_translate(text), **none}
