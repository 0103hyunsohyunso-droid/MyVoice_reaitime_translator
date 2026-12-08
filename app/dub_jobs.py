"""앱의 '영상 더빙' (12-08): 영상을 올리면 나오는 사람마다 그 사람 목소리 그대로 다른 언어로 (pipeline/dub.py).

  POST   /api/dub/upload            영상을 8 MB 조각으로 차례대로 올림 (RunPod 주소는 한 번에 큰 파일을 못 받음)
                                    폼: idx · total · name · size · lang · consent(=1) · file  (+ 두 번째 조각부터 id)
  GET    /api/dub                   내 더빙 목록 (최근 것부터)
  GET    /api/dub/{id}              하나 자세히 (진행 단계 · 퍼센트 · 남은 시간 · 끝났으면 사람 · 문장)
  DELETE /api/dub/{id}              지우기 (만드는 중이면 멈추고 지움)
  GET    /api/dub/{id}/file/{이름}   결과 파일: dubbed.mp4 · orig · subs_<언어>.vtt · speakers/spk<n>_(track|dub|ref).m4a
                                    (로그인 열쇠 없이 — id 를 아는 사람만. <video src> 가 열쇠를 못 붙여서)

만들기는 서버 안이 아니라 따로 띄운 프로세스(scripts/dub_job.py)에서 한 번에 하나씩 한다 → 동시통역이 느려지지 않고,
끝나면 GPU 메모리도 돌려줌. 결과는 MYVOICE_DUB_DIR (Pod: 컨테이너 디스크 /root/work/dub_jobs — Pod 을 끄면 사라짐).
배우 목소리가 든 결과라 만든 사람만 목록에서 볼 수 있고, 공개하지 않는다."""
from __future__ import annotations

import functools
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app import accounts

ROOT = Path(__file__).resolve().parents[1]
_default = "/root/work/dub_jobs" if os.access("/root", os.W_OK) and Path("/root/work").exists() else str(ROOT / "data" / "dub_jobs")
DIR = Path(os.getenv("MYVOICE_DUB_DIR", _default))
MAX_MB = int(os.getenv("MYVOICE_DUB_MAX_MB", "2048"))
CHUNK_MB = 8
LANGS = ("en", "zh", "ja", "es", "fr", "de")
EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi")
SPEED = 4.5                       # 만드는 데 영상 길이의 약 몇 배 (12-08 장면 4개: 4.1~5.2배)
FILES = re.compile(r"^(dubbed\.mp4|orig|subs_[a-z]{2}\.vtt|speakers/spk\d{1,2}_(track|dub|ref)\.m4a)$")
# 진행 단계 → 전체 퍼센트 구간
STAGES = {"upload": (0, 0), "queued": (0, 0), "separate": (0, 5), "asr": (5, 15), "voices": (15, 45),
          "translate": (45, 65), "tighten": (65, 68), "mix": (68, 95), "finish": (95, 99), "done": (100, 100)}

router = APIRouter()
_lock = threading.RLock()
_run = {"thread": None, "id": None, "proc": None}


class Err(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _who(req: Request) -> str:
    h = req.headers.get("authorization", "")
    tok = h[7:].strip() if h.lower().startswith("bearer ") else ""
    try:
        return accounts.me(tok)["email"]
    except accounts.AuthError as e:
        raise Err(str(e), e.status)


def _jd(jid: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,40}", jid or ""):
        raise Err("없는 더빙이에요", 404)
    return DIR / jid


def _read(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _write(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(p)


def _job(jid: str, owner: str | None = None) -> dict:
    j = _read(_jd(jid) / "job.json")
    if not j or (owner is not None and j.get("owner") != owner):
        raise Err("없는 더빙이에요", 404)
    return j


def _set(jid: str, **kw) -> dict:
    with _lock:
        j = _job(jid)
        j.update(kw)
        _write(_jd(jid) / "job.json", j)
        return j


def view(j: dict, full: bool = False) -> dict:
    """앱에 보여 줄 모양: 상태 · 단계 · 퍼센트 · 남은 시간(초)."""
    d = _jd(j["id"])
    st = _read(d / "status.json", {}) if j["status"] == "running" else {}
    stage = {"uploading": "upload", "queued": "queued", "done": "done"}.get(j["status"], st.get("stage", "separate"))
    a, b = STAGES.get(stage, (0, 0))
    done, total = st.get("done", 0), max(1, st.get("total", 1))
    pct = round(a + (b - a) * min(1.0, done / total), 1) if j["status"] in ("running", "done") else 0.0
    if j["status"] == "uploading":
        pct = round(100 * j.get("received", 0) / max(1, j.get("total", 1)), 1)
    eta = None
    if j["status"] == "running" and j.get("started"):
        el = time.time() - j["started"]
        eta = round(el * (100 - pct) / pct) if pct >= 8 else round(max(0.0, j.get("seconds", 0) * SPEED - el))
    elif j["status"] == "queued":
        eta = round(j.get("seconds", 0) * SPEED)
    out = {k: j.get(k) for k in ("id", "name", "lang", "status", "created", "seconds", "size", "message")}
    out.update(stage=stage, done=done, total=total, pct=pct, eta_s=eta,
               queue=_queue_pos(j["id"]) if j["status"] == "queued" else 0)
    if full and j["status"] == "done":
        out["result"] = _read(d / "result.json", {})
    return out


def _queue_pos(jid: str) -> int:
    q = [j for j in _all() if j["status"] == "queued"]
    q.sort(key=lambda j: j.get("queued_at", j["created"]))
    return next((i + 1 for i, j in enumerate(q) if j["id"] == jid), 0)


def _all() -> list[dict]:
    if not DIR.exists():
        return []
    return [j for j in (_read(p / "job.json") for p in DIR.iterdir() if p.is_dir()) if j]


def _duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, timeout=60)
    return float(r.stdout.strip())


def _has_audio(path: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True, timeout=60)
    return bool(r.stdout.strip())


# ---------- 만들기 (따로 띄운 프로세스, 한 번에 하나) ----------
def _runner_cmd(d: Path) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / "dub_job.py"), str(d)]


def _worker():
    while True:
        with _lock:
            q = sorted((j for j in _all() if j["status"] == "queued"), key=lambda j: j.get("queued_at", j["created"]))
            if not q:
                _run["thread"] = None
                return
            j = _set(q[0]["id"], status="running", started=time.time(), message="")
        d = _jd(j["id"])
        (d / "status.json").unlink(missing_ok=True)
        with open(d / "log.txt", "a") as log:
            proc = subprocess.Popen(_runner_cmd(d), stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                    env={**os.environ, "PYTHONPATH": str(ROOT)})
            _run.update(id=j["id"], proc=proc)
            rc = proc.wait()
        _run.update(id=None, proc=None)
        if not d.exists():                    # 만드는 중에 지움
            continue
        st = _read(d / "status.json", {})
        if rc == 0 and st.get("stage") == "done" and (d / "result.json").exists():
            _set(j["id"], status="done", finished=time.time())
        else:
            msg = st.get("message") or ("멈췄어요" if rc and rc < 0 else "더빙하다가 문제가 생겼어요")
            _set(j["id"], status="error", message=msg, finished=time.time())


def _kick():
    with _lock:
        if _run["thread"] is None:
            t = threading.Thread(target=_worker, name="dub-worker", daemon=True)
            _run["thread"] = t
            t.start()


def resume() -> None:
    """서버를 다시 켰을 때: 만들던 것은 처음부터 다시 줄 세우고, 줄 선 것을 이어서 만든다."""
    n = 0
    for j in _all():
        if j["status"] == "running":
            _set(j["id"], status="queued", message="서버가 다시 켜져서 처음부터 다시 만들어요")
            n += 1
        if j["status"] == "queued":
            n += 1
    if n:
        _kick()


# ---------- API ----------
def _api(fn):
    @functools.wraps(fn)                    # FastAPI 가 원래 함수의 인자 모양을 보게
    async def wrap(*a, **kw):
        try:
            return await fn(*a, **kw)
        except Err as e:
            return JSONResponse({"error": str(e)}, e.status)
    return wrap


@router.post("/api/dub/upload")
async def upload(req: Request, idx: int = Form(...), total: int = Form(...), name: str = Form(""), size: int = Form(0),
                 lang: str = Form("en"), consent: str = Form(""), id: str = Form(""), file: UploadFile = File(...)):
    try:
        owner = _who(req)
        if idx == 0 and not id:
            ext = Path(name).suffix.lower()
            if ext not in EXTS:
                raise Err("mp4 · mov · mkv · webm 영상만 올릴 수 있어요")
            if lang not in LANGS:
                raise Err("지원하지 않는 언어예요")
            if consent != "1":
                raise Err("영상 속 목소리를 써도 되는지 확인해 주세요")
            if size <= 0 or size > MAX_MB * 1024 * 1024:
                raise Err(f"영상은 {MAX_MB // 1024} GB 까지 올릴 수 있어요")
            DIR.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(DIR).free < size * 4 + 2 * 1024 ** 3:
                raise Err("서버 저장 공간이 모자라요. 예전 더빙을 지워 주세요", 507)
            jid = secrets.token_urlsafe(12)
            d = DIR / jid
            d.mkdir(parents=True)
            stem = re.sub(r"[^\w.-]", "_", Path(name).stem)[:60] or "video"
            j = {"id": jid, "owner": owner, "name": Path(name).name[:120], "stem": stem, "lang": lang, "size": size,
                 "total": total, "received": 0, "video": "input" + ext, "status": "uploading", "created": time.time()}
            _write(d / "job.json", j)
        else:
            j = _job(id, owner)
            if j["status"] != "uploading":
                raise Err("이미 다 올린 영상이에요", 409)
            if idx != j["received"]:
                return JSONResponse({"error": "조각 순서가 맞지 않아요", "expect": j["received"], "id": j["id"]}, 409)
        d = _jd(j["id"])
        with open(d / j["video"], "ab") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)
        j = _set(j["id"], received=idx + 1)
        if idx + 1 < j["total"]:
            return {"id": j["id"], "received": idx + 1}
        try:                                           # 다 받음 → 길이 재고 줄 세우기
            sec = _duration(d / j["video"])
            if not _has_audio(d / j["video"]):
                raise ValueError("no audio")
        except Exception:
            _set(j["id"], status="error", message="영상(소리)을 읽을 수 없어요. 다른 파일로 해 주세요")
            return JSONResponse({"error": "영상(소리)을 읽을 수 없어요. 다른 파일로 해 주세요", "id": j["id"]}, 400)
        j = _set(j["id"], status="queued", seconds=round(sec, 1), queued_at=time.time())
        _kick()
        return view(j)
    except Err as e:
        return JSONResponse({"error": str(e)}, e.status)


@router.get("/api/dub")
@_api
async def list_jobs(req: Request):
    owner = _who(req)
    js = sorted((j for j in _all() if j.get("owner") == owner), key=lambda j: -j["created"])
    return {"jobs": [view(j) for j in js], "langs": list(LANGS), "max_mb": MAX_MB, "chunk_mb": CHUNK_MB, "speed": SPEED}


@router.get("/api/dub/{jid}")
@_api
async def get_job(jid: str, req: Request):
    return view(_job(jid, _who(req)), full=True)


@router.delete("/api/dub/{jid}")
@_api
async def delete_job(jid: str, req: Request):
    _job(jid, _who(req))
    with _lock:
        if _run["id"] == jid and _run["proc"] is not None:
            _run["proc"].kill()
        shutil.rmtree(_jd(jid), ignore_errors=True)
    return {"ok": True}


@router.get("/api/dub/{jid}/file/{path:path}")
async def job_file(jid: str, path: str, dl: int = 0):
    try:
        j = _job(jid)
    except Err as e:
        return JSONResponse({"error": str(e)}, e.status)
    if not FILES.match(path):
        return JSONResponse({"error": "없는 파일이에요"}, 404)
    d = _jd(jid)
    f = d / j["video"] if path == "orig" else d / "out" / path
    if not f.is_file():
        return JSONResponse({"error": "없는 파일이에요"}, 404)
    name = f"{j.get('stem', 'video')}_{j['lang']}.mp4" if path == "dubbed.mp4" and dl else None
    return FileResponse(f, filename=name, headers={"Cache-Control": "private, max-age=3600"})
