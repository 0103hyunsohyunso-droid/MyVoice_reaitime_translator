// 서버 계정(app/accounts.py)과 이 기기의 상태를 맞추는 곳.
// 계정에는 이름 · 지금 쓰는 목소리(profile) · 내가 녹음한 목소리(voice)가 저장된다.
import { state, update, logout } from "./store.js";
import { api } from "./api.js";
import { setSink } from "./audio.js";

// 가입/로그인 → 계정에 저장된 이름·목소리를 그대로 불러온다.
// 통역 소리가 나가는 곳은 로그인할 때마다 기본(스피커·이어폰)으로 되돌린다 (12-08 test8: 전에 고른 BlackHole 이
// 남아 있어서 소리가 안 들림). 화상회의로 보낼 때만 설정·작은 창에서 다시 고른다. 새로 고침해도 고른 값은 유지.
export async function signIn(mode, email, password) {
  const a = api().auth;
  const r = await (mode === "signup" ? a.signup(email, password) : a.login(email, password));
  const u = r.user || {};
  setSink("");
  update({
    account: { email: u.email || email, token: r.token, demo: !!state.demo },
    name: u.name || "",
    profile: u.profile || "",
    voice: u.voice || "",
    sink: "",
    sinkLabel: "",
  });
  return u;
}

// 이름·목소리가 바뀌면 계정에도 저장 (실패해도 앱은 계속: 다음에 앱을 열 때 다시 맞춘다)
export async function remember(patch) {
  if (!state.account) return;
  try {
    await api().auth.update(patch);
  } catch (e) {
    console.warn("계정에 저장하지 못했어요:", e.message);
  }
}

export async function signOut() {
  try { await api().auth.logout(); } catch { /* 서버가 꺼져 있어도 이 기기에서는 로그아웃 */ }
  logout();
}

// 앱을 열 때: 로그인이 아직 유효한지 확인하고 계정의 이름·목소리로 맞춘다.
// 결과: "none"(로그인 안 함) · "ok" · "changed"(다른 기기에서 바뀐 게 있음) · "expired" · "mode" · "offline"
export async function checkAccount() {
  if (!state.account) return "none";
  if (!!state.account.demo !== !!state.demo) { // 데모 계정으로 진짜 서버를 쓰거나 그 반대인 경우
    logout();
    return "mode";
  }
  let u;
  try {
    u = (await api().auth.me()).user || {};
  } catch (e) {
    if (e.status === 401) { logout(); return "expired"; }
    return "offline";
  }
  const patch = {};
  for (const k of ["name", "profile", "voice"]) if (u[k] && u[k] !== state[k]) patch[k] = u[k];
  if (Object.keys(patch).length) update(patch);
  // 기기에만 있고 계정에 없는 값은 계정으로 올린다
  const up = {};
  for (const k of ["name", "profile", "voice"]) if (!u[k] && state[k]) up[k] = state[k];
  if (Object.keys(up).length) remember(up);
  return Object.keys(patch).length ? "changed" : "ok";
}
