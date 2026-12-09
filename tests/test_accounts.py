"""앱 계정(app/accounts.py + /api/auth/*) 테스트. GPU 없이 돈다."""
import json


def _client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app.server as S
    from app import accounts
    monkeypatch.setattr(accounts, "PATH", tmp_path / "accounts.json")
    return TestClient(S.app), accounts


def test_signup_login_me_logout(tmp_path, monkeypatch):
    c, accounts = _client(tmp_path, monkeypatch)
    r = c.post("/api/auth/signup", json={"email": " Me@Test.com ", "password": "secret1"})
    assert r.status_code == 200, r.text
    tok = r.json()["token"]
    assert r.json()["user"] == {"email": "me@test.com", "name": "", "profile": "", "voice": ""}

    # 같은 이메일로 또 가입 → 409, 잘못된 형식·짧은 비밀번호 → 400
    assert c.post("/api/auth/signup", json={"email": "me@test.com", "password": "secret1"}).status_code == 409
    assert c.post("/api/auth/signup", json={"email": "nope", "password": "secret1"}).status_code == 400
    assert c.post("/api/auth/signup", json={"email": "a@b.cc", "password": "123"}).status_code == 400

    # 내 정보: 이름·프로필 저장 → 다시 로그인해도 그대로
    h = {"Authorization": f"Bearer {tok}"}
    r = c.post("/api/auth/me", headers=h, json={"name": "이현서", "profile": "이현서_np"})
    assert r.json()["user"]["profile"] == "이현서_np", r.text
    r = c.post("/api/auth/me", headers=h, json={"voice": "이현서_2"})  # 보내지 않은 칸은 그대로
    assert r.json()["user"] == {"email": "me@test.com", "name": "이현서", "profile": "이현서_np", "voice": "이현서_2"}
    assert c.post("/api/auth/me", headers=h, json={"profile": "../etc"}).status_code == 400
    assert c.get("/api/auth/me").status_code == 401

    assert c.post("/api/auth/login", json={"email": "me@test.com", "password": "wrong!!"}).status_code == 401
    assert c.post("/api/auth/login", json={"email": "who@test.com", "password": "secret1"}).status_code == 401
    r = c.post("/api/auth/login", json={"email": "ME@test.com", "password": "secret1"})
    assert r.status_code == 200 and r.json()["user"]["name"] == "이현서"
    tok2 = r.json()["token"]
    assert tok2 != tok

    # 로그아웃한 토큰은 더 못 씀, 다른 토큰은 그대로
    assert c.post("/api/auth/logout", headers=h).status_code == 200
    assert c.get("/api/auth/me", headers=h).status_code == 401
    assert c.get("/api/auth/me", headers={"Authorization": f"Bearer {tok2}"}).status_code == 200


def test_passwords_and_tokens_not_stored_in_plain_text(tmp_path, monkeypatch):
    c, accounts = _client(tmp_path, monkeypatch)
    tok = c.post("/api/auth/signup", json={"email": "x@y.zz", "password": "hunter22"}).json()["token"]
    raw = (tmp_path / "accounts.json").read_text()
    assert "hunter22" not in raw and tok not in raw
    assert json.loads(raw)["users"]["x@y.zz"]["pw"].startswith("scrypt$")


def test_renamed_voice_follows_new_name(tmp_path, monkeypatch):
    """12-09: 계정에 옛 목소리 이름(이현서_ft)이 남아 있어도 새 이름(이현서)으로 돌려줌 → 앱이 녹음 화면을 띄우지 않음."""
    c, accounts = _client(tmp_path, monkeypatch)
    tok = c.post("/api/auth/signup", json={"email": "t6@test.com", "password": "secret1"}).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}
    db = json.loads((tmp_path / "accounts.json").read_text())
    db["users"]["t6@test.com"]["profile"] = "이현서_ft"          # 이름 바꾸기 전에 저장된 계정
    (tmp_path / "accounts.json").write_text(json.dumps(db, ensure_ascii=False))
    assert c.get("/api/auth/me", headers=h).json()["user"]["profile"] == "이현서"
    assert c.post("/api/auth/login", json={"email": "t6@test.com", "password": "secret1"}).json()["user"]["profile"] == "이현서"
    assert c.post("/api/auth/me", headers=h, json={"profile": "이현서_ft"}).json()["user"]["profile"] == "이현서"
    assert json.loads((tmp_path / "accounts.json").read_text())["users"]["t6@test.com"]["profile"] == "이현서"
