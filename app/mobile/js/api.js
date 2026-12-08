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
    err.data = data;       // 예: 영상 조각 순서가 어긋나면 { expect: 서버가 기다리는 조각 번호 }
    throw err;
  }
  return data;
}

const bearer = () => (state.account?.token ? { Authorization: "Bearer " + state.account.token } : {});
const post = (body) => ({ method: "POST", headers: { "Content-Type": "application/json", ...bearer() }, body: JSON.stringify(body) });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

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

  // 쓸수록 닮아 가는 목소리 (서버 pipeline/voice_learn.py): 모은 양·학습 상태 / 모은 목소리 지우기
  learnStatus: (profile) => call("/api/voice/learn?profile=" + encodeURIComponent(profile)),
  // '목소리 만들기' 뒤 실시간 목소리를 다 맞췄는지 (약 4분): { ready, status, elapsed_s, expected_s, left_s }
  voiceReady: (profile) => call("/api/voice/ready?profile=" + encodeURIComponent(profile)),
  learnDelete: (profile) => call("/api/voice/learn?profile=" + encodeURIComponent(profile), { method: "DELETE" }),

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

  // 동시통역 WebSocket (/ws/live, 서버 app/live.py): 말하는 도중에 내 목소리 영어가 함께 나온다.
  // 보내기: 16 kHz Int16 PCM(바이너리) / {"type":"stop"} / {"type":"lang","lang":"ja"} (통역 중 언어 바꾸기, 12-08)
  // 받기: ready{sr, lang} · src{lang: 말한 언어} · lang{lang, ok, ms|message: 언어 바꾸기 결과} · ko(말한 말 — 한국어가 아니어도 type 은 "ko") · en(번역 자막 — 다른 언어여도 type 은 "en") · error (텍스트) / 내 목소리 번역 Int16 PCM 조각 (바이너리, ready 의 sr)
  // ready 는 서버가 Gemini 연결 + 목소리 변환 준비를 마쳐야 풀린다 (보통 1~2초).
  connectSim(h) {
    // 고른 목소리(state.profile)로 변환하도록 이름을 같이 보낸다 (서버: 전용 학습 모델 또는 등록 녹음으로 흉내)
    // learn=1: '쓸수록 닮아 가기'를 켰을 때. 고른 목소리 주인이 한 말만 모은다 (서버 화자 확인)
    // owner: 계정 주인 목소리 — 다른 사람 목소리(예: 엄마)를 골라 쓸 때 계정 주인이 한 말은 서버가 버림
    const p = new URLSearchParams();
    if (state.profile) p.set("profile", state.profile);
    if (learnOn()) p.set("learn", "1");
    if (learnOn() && state.voice) p.set("owner", state.voice);
    if (state.lang && state.lang !== "en") p.set("lang", state.lang);   // zh·ja·es·fr·de (서버 app/live.py LANGS)
    const q = p.toString() ? "?" + p : "";
    const ws = new WebSocket(serverBase().replace(/^http/, "ws") + "/ws/live" + q);
    ws.binaryType = "arraybuffer";
    let ok = false;
    const ready = new Promise((res, rej) => {
      const fail = (msg) => { if (!ok) { ok = true; rej(new Error(msg)); } };
      setTimeout(() => fail("동시통역 서버가 응답하지 않아요"), 20000);
      ws.onerror = () => fail("동시통역 서버에 연결하지 못했어요");
      ws.onclose = () => { fail("동시통역 서버에 연결하지 못했어요"); h.onClose?.(); };
      ws.onmessage = (e) => {
        if (typeof e.data !== "string") return h.onPcm(e.data);
        let m;
        try { m = JSON.parse(e.data); } catch { return; }
        if (m.type === "ready" && !ok) { ok = true; res(m); }
        else if (m.type === "error" && !ok) fail(m.message);
        h.onMessage(m);
      };
    });
    const open = () => ws.readyState === 1;
    return {
      ready,
      send: (buf) => open() && ws.send(buf),
      config: () => {},                                   // 동시통역은 설정 없음 (기존 통로와 모양만 맞춤)
      stop: () => open() && ws.send(JSON.stringify({ type: "stop" })),
      lang: (code) => open() && ws.send(JSON.stringify({ type: "lang", lang: code })),
      close: () => ws.close(),
    };
  },

  // 영상 더빙 (서버 app/dub_jobs.py): 영상 올리기 → 서버가 줄 세워 하나씩 만듦 → 진행 보기 → 결과 보기·받기
  dub: {
    list: () => call("/api/dub", { headers: bearer() }),          // { jobs, langs, max_mb, chunk_mb, speed }
    get: (id) => call("/api/dub/" + encodeURIComponent(id), { headers: bearer() }),
    remove: (id) => call("/api/dub/" + encodeURIComponent(id), { method: "DELETE", headers: bearer() }),
    // 결과 파일 주소 (dubbed.mp4 · orig · subs_en.vtt · speakers/spk0_dub.m4a …). <video src> 는 로그인 열쇠를
    // 못 실어서 주소 자체(아무도 못 맞히는 더빙 id)로 막는다. dl=1 이면 '영상이름_en.mp4' 로 내려받기
    fileUrl: (id, path, dl) => `${serverBase()}/api/dub/${encodeURIComponent(id)}/file/${path}${dl ? "?dl=1" : ""}`,
    // 영상을 8 MB 조각으로 나눠 차례로 올린다 (RunPod 주소는 한 번에 큰 파일을 못 받음).
    // 끊기면 같은 조각을 다시 보내고, 서버가 다른 조각을 기다리면(409 expect) 거기서부터 잇는다.
    async upload(file, lang, { onProgress, signal, chunkMb = 8 } = {}) {
      const CH = chunkMb * 1024 * 1024;
      const total = Math.max(1, Math.ceil(file.size / CH));
      let id = "", idx = 0, tries = 0, last = null;
      while (idx < total) {
        const fd = new FormData();
        fd.append("idx", idx); fd.append("total", total);
        fd.append("name", file.name); fd.append("size", file.size);
        fd.append("lang", lang); fd.append("consent", "1");
        if (id) fd.append("id", id);
        fd.append("file", file.slice(idx * CH, (idx + 1) * CH), "part");
        try {
          last = await call("/api/dub/upload", { method: "POST", headers: bearer(), body: fd, signal });
          id = last.id || id; idx++; tries = 0;
          onProgress?.(idx / total, id);
        } catch (e) {
          if (signal?.aborted) { e.aborted = true; e.id = id; throw e; }
          if (e.status === 409 && e.data?.expect != null) { idx = e.data.expect; continue; }
          if ((e.status && e.status < 500) || ++tries > 4) { e.id = e.data?.id || id; throw e; }
          await sleep(1500 * tries);                       // 잠깐 끊김 → 조금 쉬었다가 같은 조각 다시
        }
      }
      return last;
    },
  },
};

export const api = () => (state.demo ? demo : real);

// 모으기를 서버에 요청하는지: 스위치 + 목소리를 골랐음. 고른 목소리가 남의 것(예: 엄마)이어도 모은다 (12-06).
// 기본(시험용)·전용 학습 목소리는 서버가 안 모으고(app.live.learn_target), 그 목소리 주인이 한 말만 남긴다
// (화자 확인 + 계정 주인과 비교, pipeline/voice_learn.accept). 동시통역·문장 단위 모두.
export const learnOn = () => !!(state.learn && state.profile);
