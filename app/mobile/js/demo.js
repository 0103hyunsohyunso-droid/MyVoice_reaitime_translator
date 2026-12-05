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

// 데모 계정: 서버가 없으니 형식만 맞으면 들어가고, 이름·목소리는 이 기기에만 남는다
const demoUser = () => ({ email: state.account?.email || "", name: state.name, profile: state.profile, voice: state.voice });

export const demo = {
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
