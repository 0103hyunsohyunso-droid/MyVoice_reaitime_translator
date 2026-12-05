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


app.mount("/app", StaticFiles(directory=MOBILE, html=True), name="mobile")
app.include_router(live.router)   # 실시간 번역기 (B 경로): /ws/live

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
    return prof.list_profiles()


@app.post("/api/enroll/clip")
async def enroll_clip(name: str = Form(...), emotion: str = Form(...), file: UploadFile = File(...)):
    if emotion not in config.EMOTIONS:
        return JSONResponse({"error": "unknown emotion"}, 400)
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


# ---------- 쓸수록 닮아 가는 목소리 (동시통역 중 모은 내 목소리로 자동 학습, pipeline/voice_learn.py) ----------
@app.get("/api/voice/learn")
async def voice_learn_status(profile: str):
    return voice_learn.status(profile)


@app.delete("/api/voice/learn")
async def voice_learn_delete(profile: str):
    """모은 목소리·학습 결과 전부 지우기 (등록 녹음은 남김). 다음 연결부터 등록 녹음으로 흉내."""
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
    opts = {"profile": None, "transfer": True, "evaluate": False, "emotion": None, "stream": config.STREAM}
    queue: asyncio.Queue = asyncio.Queue()

    async def run_stream(y, uid):
        """엔진 제너레이터를 별도 스레드에서 돌리고, 나오는 청크를 바로바로 전송."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def produce():
            try:
                for item in engine().process_stream(y, opts["profile"], emotion_transfer=opts["transfer"],
                                                    emotion_override=opts["emotion"]):
                    loop.call_soon_threadsafe(q.put_nowait, item)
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
                await sock.send_bytes(wav_bytes(val, config.TTS_SAMPLE_RATE))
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
            wav = res.pop("wav")
            tracker.add(res)
            await sock.send_text(json.dumps({"type": "result", "id": uid, **res}, ensure_ascii=False))
            await sock.send_bytes(wav_bytes(wav, config.TTS_SAMPLE_RATE))

    task = asyncio.create_task(worker())
    was_speech = False
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                for utt in seg.push(pcm):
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
                        await queue.put(utt)
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
