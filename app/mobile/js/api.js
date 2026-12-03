// 서버(app/server.py)와 주고받는 부분. 데모 모드면 demo.js의 가짜 서버를 쓴다.
import { state } from "./store.js";
import { demo } from "./demo.js";

export function serverBase() {
  if (state.server) return state.server.trim().replace(/\/+$/, "");
  if (/^https?:$/.test(location.protocol)) return location.origin; // 서버가 이 앱을 직접 띄운 경우
  return ""; // 설치형 앱: 설정에서 주소를 넣어야 함
}

async function call(path, init = {}) {
  const base = serverBase();
  if (!base) throw new Error("설정에서 서버 주소를 넣어 주세요");
  let r;
  try {
    r = await fetch(base + path, init);
  } catch {
    throw new Error("서버에 연결할 수 없어요");
  }
  let data = null;
  try { data = await r.json(); } catch { /* 본문 없음 */ }
  if (!r.ok) {
    const err = new Error(data?.error || `서버 오류 (${r.status})`);
    err.status = r.status; // 401 = 로그인이 풀림
    throw err;
  }
  return data;
}

const bearer = () => (state.account?.token ? { Authorization: "Bearer " + state.account.token } : {});
const post = (body) => ({ method: "POST", headers: { "Content-Type": "application/json", ...bearer() }, body: JSON.stringify(body) });

const real = {
  script: () => call("/api/script"),     // 녹음 대본 (웹 앱과 같은 서버 대본)
  profiles: () => call("/api/profiles"),

  // 계정 (app/accounts.py)
  auth: {
    signup: (email, password) => call("/api/auth/signup", post({ email, password })),
    login: (email, password) => call("/api/auth/login", post({ email, password })),
    me: () => call("/api/auth/me", { headers: bearer() }),
    update: (patch) => call("/api/auth/me", post(patch)),
    logout: () => call("/api/auth/logout", post({})),
  },

  enrollClip(name, emotion, wav) {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("emotion", emotion);
    fd.append("file", wav, "clip.wav");
    return call("/api/enroll/clip", { method: "POST", body: fd });
  },
  build(name) {
    const fd = new FormData();
    fd.append("name", name);
    return call("/api/enroll/build", { method: "POST", body: fd });
  },

  // 실시간 통역 WebSocket.  보내기: 16 kHz Int16 PCM(바이너리) / 설정 JSON
  // 받기: vad · processing · meta · (WAV 청크들) · done · result · error · empty
  connectLive(h) {
    const ws = new WebSocket(serverBase().replace(/^http/, "ws") + "/ws");
    ws.binaryType = "arraybuffer";
    const ready = new Promise((res, rej) => {
      ws.onopen = () => res();
      ws.onerror = () => rej(new Error("실시간 연결에 실패했어요"));
    });
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return h.onAudio(e.data);
      try { h.onMessage(JSON.parse(e.data)); } catch (err) { console.warn(err); }
    };
    ws.onclose = () => h.onClose?.();
    const open = () => ws.readyState === 1;
    return {
      ready,
      send: (buf) => open() && ws.send(buf),
      config: (o) => open() && ws.send(JSON.stringify({ type: "config", ...o })),
      flush: () => open() && ws.send(JSON.stringify({ type: "flush" })),
      close: () => ws.close(),
    };
  },
};

export const api = () => (state.demo ? demo : real);
