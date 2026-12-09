"""웹 앱 서버 (FastAPI + WebSocket).

실행:  bash scripts/run_server.sh   (= uvicorn app.server:app --host 0.0.0.0 --port 8000)
브라우저 마이크는 HTTPS(또는 localhost)에서만 동작 → RunPod에서는 https://<pod-id>-8000.proxy.runpod.net 으로 접속.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline import config, metrics
from pipeline import profile as prof
from pipeline import prosody as P
from pipeline import voice_learn
from pipeline.vad import Segmenter

from app import accounts
from app import dub_jobs
from app import live

STATIC = Path(__file__).parent / "static"
MOBILE = Path(__file__).parent / "mobile"   # 휴대폰용 앱 화면 (https://<주소>/app/)
app = FastAPI(title="MyVoice Translator")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# 설치형 앱(capacitor://localhost 등)이나 내 컴퓨터(localhost)에서 띄운 앱 화면이 이 서버 API를 부를 수 있게 허용
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=os.getenv(
        "MYVOICE_CORS", r"^(capacitor|ionic)://localhost$|^https?://(localhost|127\.0\.0\.1)(:\d+)?$"),
    allow_methods=["*"], allow_headers=["*"],
)


@app.get("/app", include_in_schema=False)
def mobile_root():
    return RedirectResponse("/app/")


class _FreshStatic(StaticFiles):
    """앱 화면 파일: 브라우저가 열 때마다 바뀌었는지 서버에 확인하게 한다 (안 바뀌었으면 304 라 빠름).
    이 헤더가 없으면 Chrome 이 파일 날짜만 보고 '며칠은 그대로 써도 된다'고 짐작해 옛 파일을 섞어 쓴다.
    그러면 새 파일이 옛 파일에 없는 이름을 찾다가 시작 화면에서 멈춤 (12-05 사용자 Chrome 에서 실제로 겪음)."""

    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        r.headers["Cache-Control"] = "no-cache"
        return r


app.mount("/app", _FreshStatic(directory=MOBILE, html=True), name="mobile")
app.include_router(live.router)   # 실시간 번역기 (B 경로): /ws/live
app.include_router(dub_jobs.router)   # 영상 더빙 (12-08): /api/dub — 영상 속 사람마다 그 목소리 그대로 다른 언어로
voice_learn.set_quick_runner(live.quick_tune)   # 목소리 맞추기를 서버 안에서 바로 (약 1분, 예전 프로세스 길은 약 5분 40초)

_engine = None
tracker = metrics.Tracker()
gpu_lock = asyncio.Lock()  # GPU 작업은 한 번에 하나씩


def engine():
    global _engine
    if _engine is None:
        from pipeline.engine import Engine
        _engine = Engine()
    return _engine


def wav_bytes(y: np.ndarray, sr: int) -> bytes:
    b = io.BytesIO()
    sf.write(b, y, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


@app.on_event("startup")
async def _warm():
    dub_jobs.resume()                 # 서버를 다시 켜기 전에 줄 서 있던 영상 더빙을 이어서
    if os.getenv("MYVOICE_LIVE_PRELOAD", "0") == "1":
        await asyncio.to_thread(live.preload)
    if os.getenv("MYVOICE_WARMUP", "1") == "1":
        await asyncio.to_thread(engine().warmup)
        print("[server] 예열 완료")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/script")
def script():
    return prof.ENROLL_SCRIPT


@app.get("/api/profiles")
def profiles():
    rows = prof.list_profiles()
    for r in rows:                                   # 아직 못 쓰는 목소리 표시 (앱 목소리 고르기에서 '맞추는 중' · '다시 녹음')
        ts = live.voice_ready(r["name"])             # 여기선 맞추기를 시작하지 않음 (고를 때 /api/voice/ready 가 시작)
        if not ts["ready"]:                          # failed: 여러 번 실패 · pending: 아직 안 맞춤 (고르면 시작) · 그 밖: 맞추는 중
            r[{"failed": "tune_failed", "pending": "untuned"}.get(ts["status"], "tuning")] = True
    return rows


PRESET_BUSY = "기본 목소리 이름이라 쓸 수 없어요. 다른 이름으로 해 주세요"
FT_BUSY = "전용으로 학습한 목소리 이름이라 쓸 수 없어요. 다른 이름으로 해 주세요"


def _is_ft(name: str) -> bool:
    """전용 학습 목소리(live.FT_PROFILES, 옛 이름 포함). 앱은 이미 있는 이름이면 이현서_2 처럼 피하지만 서버에서도 막음 (12-09)."""
    return prof.profile_dir(name).name in {prof.profile_dir(n).name for n in live.FT_PROFILES}


@app.get("/api/profiles/{name}/sample")
def profile_sample(name: str):
    """기본(시험용) 목소리의 '진짜 목소리' — 학습에 안 쓴 그 사람의 실제 녹음. 사용자 목소리는 내주지 않는다."""
    f = prof.preset_sample(name)
    if f is None:
        return JSONResponse({"error": "들려줄 녹음이 없어요"}, 404)
    return FileResponse(f, media_type="audio/wav")


@app.post("/api/enroll/clip")
async def enroll_clip(name: str = Form(...), emotion: str = Form(...), file: UploadFile = File(...)):
    if emotion not in config.EMOTIONS:
        return JSONResponse({"error": "unknown emotion"}, 400)
    if prof.is_preset(name):                         # 기본 목소리 폴더에 다른 사람 녹음이 섞이지 않게
        return JSONResponse({"error": PRESET_BUSY}, 400)
    if _is_ft(name):
        return JSONResponse({"error": FT_BUSY}, 400)
    y, sr = sf.read(io.BytesIO(await file.read()), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if len(y) / sr < 3:
        return JSONResponse({"error": "너무 짧아요 (3초 이상 녹음해 주세요)"}, 400)
    bad = voice_learn.enroll_problem(y, sr)          # 너무 작거나 시끄러우면 다시 녹음 (누가 어디서 녹음하든 같은 기준)
    if bad:
        return JSONResponse({"error": bad, "quality": voice_learn.quality(y, sr)}, 400)
    raw_db = voice_learn.quality(y, sr)["speech_db"]
    y = voice_learn.normalize(y, sr)                 # 휴대폰마다 다른 녹음 크기를 맞춤 (작은 녹음은 흉내·학습이 무너짐)
    gain_db = voice_learn.quality(y, sr)["speech_db"] - raw_db
    p = prof.save_clip(name, emotion, y, sr, gain_db=gain_db)  # 키운 양을 적어 둠 → 감정 기준선은 원래 크기로
    pr = P.extract(y, sr, text=prof.ENROLL_SCRIPT[emotion]["text"])
    return {"saved": p.name, "seconds": round(len(y) / sr, 1), "prosody": pr.to_dict()}


@app.post("/api/enroll/build")
async def enroll_build(name: str = Form(...)):
    if prof.is_preset(name):
        return JSONResponse({"error": PRESET_BUSY}, 400)
    if _is_ft(name):
        return JSONResponse({"error": FT_BUSY}, 400)
    try:
        async with gpu_lock:
            meta = await asyncio.to_thread(prof.build, name)
        engine().reload(prof.profile_dir(name).name)
        try:                                         # 실시간 번역 목소리: 등록 녹음으로 참조 조절 (백그라운드, GPU 있을 때)
            import torch
            if torch.cuda.is_available():
                voice_learn.start_enroll_tune(name)
        except Exception as e:
            print(f"[enroll] 참조 조절 시작 실패: {e!r}", flush=True)
        return {"ok": True, "name": prof.profile_dir(name).name, **meta}
    except Exception as e:
        return JSONResponse({"error": str(e)}, 400)


@app.get("/api/voice/ready")
def voice_ready(profile: str):
    """이 목소리를 쓸 수 있는지 = 다 맞췄는지 (목소리 만들기 뒤 약 4분). ready=False 면 left_s 초쯤 남음.
    안 맞췄거나 실패·멈춘 목소리는 여기서 다시 맞추기 시작 (앱이 그 목소리를 고르면 이걸 물어봄).
    여러 번 실패하면 status 'failed' + message → 앱이 '다시 녹음해 주세요'."""
    return live.voice_ready(profile, start=True)


# ---------- 쓸수록 닮아 가는 목소리 (동시통역 중 모은 내 목소리로 자동 학습, pipeline/voice_learn.py) ----------
@app.get("/api/voice/learn")
async def voice_learn_status(profile: str):
    # learnable: 이 목소리를 골라 쓰면 모으는지 (기본·전용 학습 목소리는 안 모음) — 앱 설정 화면 안내용
    return {**voice_learn.status(profile), "learnable": live.learn_target(profile, "1") is not None}


@app.delete("/api/voice/learn")
async def voice_learn_delete(profile: str):
    """모은 목소리·학습 결과 전부 지우기 (등록 녹음은 남김). 다음 연결부터 등록 녹음으로 흉내."""
    if prof.is_preset(profile):                      # 기본 목소리의 학습 결과는 지우지 않음 (모은 적도 없음)
        return JSONResponse({"error": "기본 목소리는 지울 게 없어요"}, 400)
    r = await asyncio.to_thread(voice_learn.delete, profile)
    live.forget(profile)
    return r


# ---------- 앱 계정 (app/mobile 로그인). 기존 API는 로그인 없이 그대로 쓸 수 있다 ----------
class Credentials(BaseModel):
    email: str = ""
    password: str = ""


class MeUpdate(BaseModel):
    name: Optional[str] = None
    profile: Optional[str] = None
    voice: Optional[str] = None


def _bearer(req: Request) -> str:
    h = req.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else ""


async def _auth(fn, *args):
    try:
        return await asyncio.to_thread(fn, *args)
    except accounts.AuthError as e:
        if e.status == 401:
            await asyncio.sleep(0.4)  # 비밀번호 마구 넣어 보기 늦추기
        return JSONResponse({"error": str(e)}, e.status)


@app.post("/api/auth/signup")
async def auth_signup(c: Credentials):
    r = await _auth(accounts.signup, c.email, c.password)
    return r if isinstance(r, JSONResponse) else {"token": r[0], "user": r[1]}


@app.post("/api/auth/login")
async def auth_login(c: Credentials):
    r = await _auth(accounts.login, c.email, c.password)
    return r if isinstance(r, JSONResponse) else {"token": r[0], "user": r[1]}


@app.get("/api/auth/me")
async def auth_me(req: Request):
    r = await _auth(accounts.me, _bearer(req))
    return r if isinstance(r, JSONResponse) else {"user": r}


@app.post("/api/auth/me")
async def auth_update(req: Request, u: MeUpdate):
    r = await _auth(accounts.update, _bearer(req), u.name, u.profile, u.voice)
    return r if isinstance(r, JSONResponse) else {"user": r}


@app.post("/api/auth/logout")
async def auth_logout(req: Request):
    await _auth(accounts.logout, _bearer(req))
    return {"ok": True}


@app.get("/api/metrics")
def get_metrics():
    return {"summary": tracker.summary(), "rows": [
        {k: v for k, v in r.items() if k not in ("wav",)} for r in tracker.rows]}


@app.get("/api/metrics.csv")
def metrics_csv():
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["text", "translation", "emotion", "out_emotion", "speaker_similarity", "emotion_transfer",
                "pitch_delta_st", "energy_delta_db", "rate_ratio", "translator", "stt_ms", "prosody_ms", "translate_ms", "tts_ms", "first_audio_ms", "total_ms"])
    for r in tracker.rows:
        t, d = r["timings"], r["delta"]
        w.writerow([r["text"], r["translation"], r["emotion"], r.get("out_emotion"), r.get("speaker_similarity"),
                    r["emotion_transfer"], d["pitch_st"], d["energy_db"], d["rate"], r.get("translator"),
                    t.get("stt_ms"), t.get("prosody_ms"), t.get("translate_ms"), t.get("tts_ms"),
                    t.get("first_audio_ms"), t.get("total_ms")])
    return PlainTextResponse(f.getvalue(), media_type="text/csv")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    """클라이언트 → 서버: 16 kHz Int16 PCM(바이너리) / 설정 JSON(텍스트)
    서버 → 클라이언트 (발화마다 id 부여)
      스트리밍:  processing → meta(번역·감정) → WAV 청크 바이너리 여러 개 → done(지연 시간)
      품질 우선: processing → result → WAV 바이너리 1개"""
    await sock.accept()
    seg = Segmenter()
    # learn/owner: 쓸수록 닮아 가기 (12-06: 문장 단위에서도 모음). owner = 계정 주인 목소리 (app.live.learn_target 참고)
    opts = {"profile": None, "transfer": True, "evaluate": False, "emotion": None, "stream": config.STREAM,
            "learn": False, "owner": None}
    queue: asyncio.Queue = asyncio.Queue()
    play = {"end": 0.0}                  # 휴대폰이 보낸 영어를 다 재생할 시각 (추정, time.monotonic)
    floor = voice_learn.Floor()          # 이 연결 마이크의 조용할 때 크기 (모을 조각 고르기용)
    tv = live.TurnVoice()                # 12-09: XTTS 영어 → 동시통역과 같은 목소리 변환 (Seed-VC)

    def played(n_samples: int, sr: int = config.TTS_SAMPLE_RATE) -> None:
        now = time.monotonic()
        play["end"] = max(play["end"], now) + n_samples / sr

    def learn_utt(utt) -> None:
        """말 한 마디를 '쓸수록 닮아 가기'에 넘김 (스레드). 영어 재생이 끝나고 0.3초 안에 시작한 말은 안 씀
        (휴대폰은 재생 중엔 마이크를 안 보내지만, 재생 끝 소리가 섞일 수 있어서)."""
        if not opts["learn"]:
            return
        name = live.learn_target(opts["profile"], "1")
        if not name or time.monotonic() - len(utt) / 16000 < play["end"] + 0.3:
            return
        for y in voice_learn.turn_pieces(utt, floor.value()):
            asyncio.get_running_loop().run_in_executor(None, voice_learn.accept, name, y, opts["owner"])

    async def run_stream(y, uid):
        """엔진 제너레이터를 별도 스레드에서 돌리고, 나오는 청크를 바로바로 전송."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        out = {"sr": config.TTS_SAMPLE_RATE}

        def produce():
            put = lambda it: loop.call_soon_threadsafe(q.put_nowait, it)
            try:
                vc = tv.get(opts["profile"])
                if vc is not None:
                    tv.start(vc)
                    out["sr"] = vc.sr
                t_xtts = t_vc = None
                for kind, val in engine().process_stream(y, opts["profile"], emotion_transfer=opts["transfer"],
                                                         emotion_override=opts["emotion"]):
                    if vc is not None and kind == "audio":     # XTTS 조각 → 내 목소리 (나오는 대로 바로)
                        t_xtts = t_xtts or time.monotonic()
                        val = tv.push(vc, val, config.TTS_SAMPLE_RATE)
                        if not len(val):
                            continue
                        t_vc = t_vc or time.monotonic()
                    elif vc is not None and kind == "done" and not val.get("empty"):
                        rest = tv.tail(vc)
                        if len(rest):
                            put(("audio", rest))
                        if t_xtts and t_vc:                     # 목소리 바꾸기로 늘어난 첫 소리 시간
                            val.setdefault("timings", {})["vc_first_ms"] = round((t_vc - t_xtts) * 1000)
                    elif kind == "meta" and vc is not None:
                        val = {**val, "vc": tv.kind}
                    put((kind, val))
            except Exception as e:
                import traceback; traceback.print_exc()
                loop.call_soon_threadsafe(q.put_nowait, ("error", repr(e)))
            loop.call_soon_threadsafe(q.put_nowait, ("end", None))

        fut = loop.run_in_executor(None, produce)
        meta = None
        while True:
            kind, val = await q.get()
            if kind == "meta":
                meta = val
                await sock.send_text(json.dumps({"type": "meta", "id": uid, **val}, ensure_ascii=False))
            elif kind == "audio":
                await sock.send_bytes(wav_bytes(val, out["sr"]))
                played(len(val), out["sr"])
            elif kind == "done":
                if val.get("empty"):
                    await sock.send_text(json.dumps({"type": "empty", "id": uid}))
                else:
                    meta.setdefault("timings", {}).update(val["timings"])
                    tracker.add(meta)
                    await sock.send_text(json.dumps({"type": "done", "id": uid, "timings": meta["timings"]}))
            elif kind == "error":
                await sock.send_text(json.dumps({"type": "error", "id": uid, "message": val}))
            elif kind == "end":
                break
        await fut

    async def worker():
        uid = 0
        while True:
            y = await queue.get()
            uid += 1
            if not opts["profile"]:
                await sock.send_text(json.dumps({"type": "error", "id": uid, "message": "프로필을 먼저 선택하세요"}))
                continue
            await sock.send_text(json.dumps({"type": "processing", "id": uid, "seconds": round(len(y) / 16000, 1)}))
            # 평가 지표 계산은 전체 음성이 필요 → 스트리밍 대신 품질 우선 모드
            use_stream = opts["stream"] and not opts["evaluate"]
            try:
                async with gpu_lock:
                    if use_stream:
                        await run_stream(y, uid)
                        continue
                    res = await asyncio.to_thread(
                        engine().process, y, opts["profile"], emotion_transfer=opts["transfer"],
                        emotion_override=opts["emotion"], evaluate=opts["evaluate"])
            except Exception as e:
                import traceback; traceback.print_exc()
                await sock.send_text(json.dumps({"type": "error", "id": uid, "message": repr(e)}))
                continue
            if res.get("empty"):
                await sock.send_text(json.dumps({"type": "empty", "id": uid}))
                continue
            wav, sr = res.pop("wav"), config.TTS_SAMPLE_RATE
            try:                                       # 동시통역과 같은 목소리로 (못 하면 XTTS 소리 그대로)
                vc = await asyncio.to_thread(tv.get, opts["profile"])
                if vc is not None:
                    t0 = time.monotonic()
                    wav, sr = await asyncio.to_thread(tv.whole, vc, wav, sr), vc.sr
                    res["vc"] = tv.kind
                    res.setdefault("timings", {})["vc_ms"] = round((time.monotonic() - t0) * 1000)
            except Exception as e:
                print(f"[ws] 목소리 바꾸기 실패 → XTTS 소리 그대로: {e!r}", flush=True)
            tracker.add(res)
            await sock.send_text(json.dumps({"type": "result", "id": uid, **res}, ensure_ascii=False))
            await sock.send_bytes(wav_bytes(wav, sr))
            played(len(wav), sr)

    task = asyncio.create_task(worker())
    was_speech = False
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                if opts["learn"]:
                    floor.feed(pcm)
                for utt in seg.push(pcm):
                    learn_utt(utt)
                    await queue.put(utt)
                if seg.in_speech != was_speech:
                    was_speech = seg.in_speech
                    await sock.send_text(json.dumps({"type": "vad", "speech": was_speech}))
            elif msg.get("text"):
                m = json.loads(msg["text"])
                if m.get("type") == "config":
                    opts.update({k: m[k] for k in opts if k in m})
                elif m.get("type") == "flush":
                    utt = seg.flush()
                    if utt is not None and len(utt) > 16000 * 0.4:
                        learn_utt(utt)
                        await queue.put(utt)
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
