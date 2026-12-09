"""앱 계정: 이메일·비밀번호 가입/로그인, 계정마다 이름과 목소리를 기억한다.

- profile: 지금 통역에 쓰는 목소리 프로필 (다른 사람이 만든 프로필을 골라 쓸 수도 있음)
- voice:   이 계정이 직접 녹음한 프로필. 앱의 '다시 녹음'은 여기에만 녹음을 더한다
           (남의 프로필, 예: 학습 코퍼스로 정성껏 만든 이현서_np 를 앱 녹음으로 덮어쓰지 않게)

- 비밀번호는 원문을 저장하지 않고 scrypt(일부러 느리게 만든 암호화 함수)로 바꾼 값만 저장한다.
- 로그인 토큰도 원문 대신 해시만 저장한다. 파일이 새어 나가도 바로 로그인에 쓸 수 없다.
- 저장 위치: 환경변수 MYVOICE_ACCOUNTS (기본: 프로필 폴더 옆 accounts.json).
  RunPod에서는 /workspace 볼륨이라 Pod를 꺼도 남는다.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from pipeline import config

PATH = Path(os.getenv("MYVOICE_ACCOUNTS", str(config.PROFILE_DIR.parent / "accounts.json")))
MIN_PW = 6
TOKEN_DAYS = 60
EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
PROFILE = re.compile(r"^[0-9A-Za-z가-힣_-]{1,40}$")  # 서버 프로필 폴더 이름 규칙 (profile._safe)

_lock = threading.Lock()


class AuthError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _load() -> dict:
    try:
        db = json.loads(PATH.read_text())
    except FileNotFoundError:
        db = {}
    db.setdefault("users", {})
    db.setdefault("tokens", {})
    return db


def _save(db: dict) -> None:
    now = time.time()
    db["tokens"] = {k: v for k, v in db["tokens"].items() if now - v["at"] < TOKEN_DAYS * 86400}
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_name(PATH.name + ".tmp")
    tmp.write_text(json.dumps(db, ensure_ascii=False, indent=1))
    os.chmod(tmp, 0o600)
    os.replace(tmp, PATH)  # 쓰는 도중에 꺼져도 파일이 깨지지 않게 한 번에 바꿔치기


def _hash_pw(pw: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def _check_pw(pw: str, stored: str) -> bool:
    _, salt, _ = stored.split("$")
    return hmac.compare_digest(_hash_pw(pw, bytes.fromhex(salt)), stored)


_DUMMY = _hash_pw("not-a-real-password")  # 없는 이메일도 같은 시간이 걸리게 (가입 여부 추측 방지)


def _th(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _renamed(p: str) -> str:
    """이름이 바뀐 목소리는 새 이름으로 (12-09 이현서_ft → 이현서). 계정에 옛 이름이 남아 있으면 앱이 목소리가
    목록에 없다고 보고 녹음 화면을 띄웠음."""
    from pipeline.profile import RENAMED
    return RENAMED.get(p, p)


def _public(email: str, u: dict) -> dict:
    return {"email": email, "name": u.get("name", ""), "profile": _renamed(u.get("profile", "")),
            "voice": _renamed(u.get("voice", ""))}


def _issue(db: dict, email: str) -> str:
    tok = secrets.token_urlsafe(32)
    db["tokens"][_th(tok)] = {"email": email, "at": int(time.time())}
    return tok


def _email(email: str) -> str:
    e = (email or "").strip().lower()
    if not EMAIL.match(e) or len(e) > 120:
        raise AuthError("이메일 형식을 확인해 주세요")
    return e


def signup(email: str, password: str) -> tuple[str, dict]:
    email = _email(email)
    if len(password or "") < MIN_PW:
        raise AuthError(f"비밀번호를 {MIN_PW}자 이상 입력해 주세요")
    if len(password) > 200:
        raise AuthError("비밀번호가 너무 길어요")
    pw = _hash_pw(password)
    with _lock:
        db = _load()
        if email in db["users"]:
            raise AuthError("이미 가입된 이메일이에요. 로그인해 주세요", 409)
        db["users"][email] = {"pw": pw, "name": "", "profile": "", "voice": "", "created": int(time.time())}
        tok = _issue(db, email)
        _save(db)
        return tok, _public(email, db["users"][email])


def login(email: str, password: str) -> tuple[str, dict]:
    email = (email or "").strip().lower()
    with _lock:
        u = _load()["users"].get(email)
    ok = _check_pw(password or "", u["pw"] if u else _DUMMY) and u is not None
    if not ok:
        raise AuthError("이메일 또는 비밀번호가 맞지 않아요", 401)
    with _lock:
        db = _load()
        tok = _issue(db, email)
        _save(db)
        return tok, _public(email, db["users"][email])


def _who(db: dict, token: str) -> str:
    t = db["tokens"].get(_th(token or ""))
    if not t or time.time() - t["at"] > TOKEN_DAYS * 86400 or t["email"] not in db["users"]:
        raise AuthError("다시 로그인해 주세요", 401)
    return t["email"]


def me(token: str) -> dict:
    with _lock:
        db = _load()
        email = _who(db, token)
        return _public(email, db["users"][email])


def update(token: str, name: str | None = None, profile: str | None = None, voice: str | None = None) -> dict:
    if name is not None:
        name = name.strip()
        if len(name) > 40:
            raise AuthError("이름은 40자까지 쓸 수 있어요")
    for v in (profile, voice):
        if v and not PROFILE.match(v):
            raise AuthError("프로필 이름이 올바르지 않아요")
    with _lock:
        db = _load()
        email = _who(db, token)
        u = db["users"][email]
        if name is not None:
            u["name"] = name
        if profile is not None:
            u["profile"] = _renamed(profile)
        if voice is not None:
            u["voice"] = _renamed(voice)
        _save(db)
        return _public(email, u)


def logout(token: str) -> None:
    with _lock:
        db = _load()
        if db["tokens"].pop(_th(token or ""), None) is not None:
            _save(db)
