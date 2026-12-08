// 데모 모드: 서버 없이 화면을 둘러볼 수 있게 서버 응답을 흉내 낸다.
// 번역 결과는 미리 준비한 예시이고, 소리는 브라우저 기본 음성(내 목소리 아님)으로 읽는다.
import { state, update } from "./store.js";
import { EMOS } from "./emo.js";
import { FALLBACK_SCRIPT } from "./script.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const SAMPLES = [
  {
    ko: "와 진짜 합격했어요! 너무 기뻐요!", en: "Oh my god, I actually passed! I'm so happy!", emotion: "happy",
    scores: { neutral: 0.04, happy: 0.84, sad: 0.0, angry: 0.12 },
    delta: { pitch_st: 2.1, pitch_var: 1.31, energy_db: 4.2, rate: 1.18 },
  },
  {
    ko: "오늘 회의는 오후 세 시에 시작합니다.", en: "Today's meeting starts at three in the afternoon.", emotion: "neutral",
    scores: { neutral: 0.78, happy: 0.1, sad: 0.07, angry: 0.05 },
    delta: { pitch_st: 0.2, pitch_var: 1.02, energy_db: 0.5, rate: 1.0 },
  },
  {
    ko: "몇 번이나 말했는데 왜 아직도 그대로예요?", en: "I've told you so many times. Why is it still the same?", emotion: "angry",
    scores: { neutral: 0.08, happy: 0.06, sad: 0.15, angry: 0.71 },
    delta: { pitch_st: 0.9, pitch_var: 1.12, energy_db: 6.5, rate: 1.12 },
  },
  {
    ko: "아쉽게도 이번에는 함께하지 못하게 됐어요.", en: "Unfortunately, I won't be able to join you this time.", emotion: "sad",
    scores: { neutral: 0.22, happy: 0.02, sad: 0.69, angry: 0.07 },
    delta: { pitch_st: -1.6, pitch_var: 0.8, energy_db: -3.1, rate: 0.85 },
  },
];

// ---------- 영상 더빙 흉내 ----------
// 진짜 더빙은 서버(GPU)가 있어야 한다. 데모는 올린 영상을 이 브라우저에서만 그대로 보여 주고,
// 단계·퍼센트·남은 시간이 움직이는 모습과 결과 화면 모양만 보여 준다 (소리는 바뀌지 않음).
const DUB_STAGES = [["separate", 5], ["asr", 15], ["voices", 45], ["translate", 65], ["tighten", 68], ["mix", 95], ["finish", 99]];
const DUB_SIM_S = 24;                       // 데모에서 만드는 데 걸리는 척하는 시간 (초)
const dubJobs = [];                         // 이 탭에만 있음 (새로 고치면 사라짐)
const DUB_LINES = [
  ["어, 왔어? 오늘 왜 이렇게 늦었어.", "Oh, you're here? Why are you so late today?"],
  ["미안, 길이 너무 막혀서.", "Sorry, the traffic was terrible."],
  ["괜찮아. 밥은 먹었고?", "It's fine. Did you eat?"],
  ["아직. 같이 먹으러 갈래?", "Not yet. Want to go eat together?"],
];

function dubView(j, full) {
  const now = Date.now() / 1000;
  let pct = 0, stage = "queued", status = j.status;
  if (status === "running") {
    pct = Math.min(99, ((now - j.started) / DUB_SIM_S) * 100);
    if (pct >= 99) { status = j.status = "done"; pct = 100; stage = "done"; }
    else stage = DUB_STAGES.find(([, end]) => pct < end)[0];
  } else if (status === "done") { pct = 100; stage = "done"; }
  const out = { id: j.id, name: j.name, lang: j.lang, status, created: j.created, seconds: j.seconds, size: j.size, message: "",
    stage, pct: Math.round(pct * 10) / 10, eta_s: status === "running" ? Math.round(DUB_SIM_S * (1 - pct / 100)) : null, queue: 0 };
  if (full && status === "done") {
    const n = DUB_LINES.length, step = Math.max(2, (j.seconds || 20) / (n + 1));
    out.result = {
      seconds: j.seconds, target: j.lang, times: {}, note: "데모 모드: 실제로 더빙하지 않고 올린 영상을 그대로 보여 줘요",
      speakers: [0, 1].map((id) => ({ id, talk_s: 6 + id * 3, ref_s: 6 + id * 3, tuned: true, files: {} })),
      lines: DUB_LINES.map(([text, tr], i) => ({ start: step * (i + 0.5), end: step * (i + 0.5) + 1.8, spk: i % 2, text, tr,
        dub_at: step * (i + 0.5), dub_s: 1.9, rate: 1, tr_long: false })),
      subs: [],
    };
  }
  return out;
}

const dub = {
  async list() { await sleep(150); return { jobs: dubJobs.map((j) => dubView(j)), langs: ["en", "zh", "ja", "es", "fr", "de"], max_mb: 2048, chunk_mb: 8, speed: 4.5 }; },
  async get(id) {
    await sleep(120);
    const j = dubJobs.find((x) => x.id === id);
    if (!j) { const e = new Error("없는 더빙이에요"); e.status = 404; throw e; }
    return dubView(j, true);
  },
  async remove(id) {
    const i = dubJobs.findIndex((x) => x.id === id);
    if (i >= 0) { URL.revokeObjectURL(dubJobs[i].url); dubJobs.splice(i, 1); }
    return { ok: true };
  },
  fileUrl(id, path) {
    const j = dubJobs.find((x) => x.id === id);
    return j && (path === "dubbed.mp4" || path === "orig") ? j.url : "";
  },
  async upload(file, lang, { onProgress, signal, seconds = 0 } = {}) {
    const id = "demo" + Math.random().toString(36).slice(2, 10);
    for (let k = 1; k <= 10; k++) {                 // 올리는 척
      await sleep(120);
      if (signal?.aborted) { const e = new Error("올리기를 멈췄어요"); e.aborted = true; e.id = ""; throw e; }
      onProgress?.(k / 10, id);
    }
    const j = { id, name: file.name, lang, size: file.size, seconds: Math.round(seconds * 10) / 10 || 20,
      created: Date.now() / 1000, started: Date.now() / 1000, status: "running", url: URL.createObjectURL(file) };
    dubJobs.unshift(j);
    return dubView(j);
  },
};

// 데모 계정: 서버가 없으니 형식만 맞으면 들어가고, 이름·목소리는 이 기기에만 남는다
const demoUser = () => ({ email: state.account?.email || "", name: state.name, profile: state.profile, voice: state.voice });

export const demo = {
  dub,
  async script() { await sleep(100); return FALLBACK_SCRIPT; },
  auth: {
    async signup(email) { await sleep(400); return { token: "demo", user: { email: email.trim().toLowerCase(), name: "", profile: "", voice: "" } }; },
    async login(email) { return demo.auth.signup(email); },
    async me() { return { user: demoUser() }; },
    async update() { return { user: demoUser() }; },
    async logout() { return { ok: true }; },
  },
  async profiles() { await sleep(120); return state.demoProfiles; },

  async enrollClip(name, emotion, wav, seconds) {
    await sleep(800);
    if (seconds < 3) throw new Error("너무 짧아요 (3초 이상 녹음해 주세요)");
    const k = { neutral: 0, happy: 1, sad: -1, angry: 0.5 }[emotion] || 0;
    return {
      saved: `${emotion}_0.wav`,
      seconds: Math.round(seconds * 10) / 10,
      prosody: { f0_mean_hz: 168 + k * 24, speech_rate: 5.6 + k * 0.6, energy_db: -24 + k * 2.5 },
    };
  },

  async build(name) {
    await sleep(2800);
    const done = state.recorded[name] || {};
    const emotions = EMOS.filter((e) => done[e] > 0);
    if (!emotions.includes("neutral")) throw new Error("평온한(neutral) 등록 음성은 꼭 필요합니다 (감정 판단의 기준선)");
    update({ demoProfiles: [...state.demoProfiles.filter((p) => p.name !== name), { name, emotions }] });
    return { ok: true, name, emotions };
  },

  async learnStatus() {
    await sleep(120);
    return { seconds: 42, clips: 9, status: "idle", next_s: 60, trained_s: 0, last: null, max_s: 600 };
  },
  async learnDelete() { await sleep(120); return { ok: true }; },
  async voiceReady() { return { ready: true, status: "none" }; },

  // 동시통역은 진짜 서버(Gemini + 내 목소리 변환)가 있어야 해서 데모에서는 안내만 한다
  connectSim() {
    return {
      ready: Promise.reject(new Error("데모 모드에서는 동시통역을 쓸 수 없어요. 위쪽 '동시통역'을 눌러 문장 단위로 바꿔 보세요")),
      send() {}, config() {}, stop() {}, close() {},
    };
  },

  connectLive(h) {
    let opts = {}, id = 0, k = 0, speaking = false, speechMs = 0, silenceMs = 0, closed = false;
    const emit = (m) => !closed && h.onMessage(m);

    async function turn(seconds) {
      const uid = ++id;
      const s = SAMPLES[k++ % SAMPLES.length];
      emit({ type: "processing", id: uid, seconds: Math.round(seconds * 10) / 10 });
      await sleep(900);
      const emotion = opts.emotion || s.emotion;
      const scores = opts.emotion ? Object.fromEntries(EMOS.map((e) => [e, e === emotion ? 1 : 0])) : s.scores;
      const timings = { stt_ms: 182, prosody_ms: 64, translate_ms: 431 };
      emit({
        type: "meta", id: uid, text: s.ko, translation: s.en, translator: "demo",
        emotion, confidence: scores[emotion], scores, acoustic_scores: s.scores, text_emotion: s.emotion,
        emotion_transfer: opts.transfer !== false, delta: s.delta,
        adjust: { speed: 1.08, target_rate: 4.9, pitch_shift_st: 0, gain_db: 0 }, timings, stream: true,
      });
      emit({ type: "demo-speak", id: uid, text: s.en });
      await sleep(500);
      emit({ type: "done", id: uid, timings: { ...timings, tts_ms: 640, first_audio_ms: 1150, total_ms: 1720 } });
    }

    return {
      ready: sleep(250),
      config(o) { opts = { ...opts, ...o }; },
      // 마이크 소리 크기로 말하는 구간을 흉내 낸다 (서버의 VAD 역할)
      send(buf) {
        const pcm = new Int16Array(buf);
        let s = 0;
        for (let i = 0; i < pcm.length; i++) s += (pcm[i] / 32768) ** 2;
        const db = 10 * Math.log10(s / Math.max(1, pcm.length) + 1e-12);
        const ms = pcm.length / 16;
        if (db > -42) {
          speechMs += ms; silenceMs = 0;
          if (!speaking && speechMs > 150) { speaking = true; emit({ type: "vad", speech: true }); }
        } else if (speaking) {
          silenceMs += ms;
          if (silenceMs >= 600) {
            speaking = false;
            emit({ type: "vad", speech: false });
            if (speechMs >= 400) turn(speechMs / 1000);
            speechMs = 0;
          }
        } else {
          speechMs = 0;
        }
      },
      flush() {
        if (speaking && speechMs >= 400) turn(speechMs / 1000);
        speaking = false; speechMs = 0;
      },
      close() { closed = true; },
      sample() { turn(2 + Math.random() * 2); },
    };
  },
};
