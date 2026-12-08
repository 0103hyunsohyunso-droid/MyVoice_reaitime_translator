// 마이크 입력(16 kHz mono)과 음성 재생. 기존 웹 앱(app/static/app.js)과 같은 방식.
const WORKLET =
  "class Cap extends AudioWorkletProcessor{process(i){const c=i[0]&&i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('cap',Cap)";
const AC = () => window.AudioContext || window.webkitAudioContext;

function micError(e) {
  const n = e?.name;
  if (n === "NotAllowedError" || n === "SecurityError") return new Error("마이크 권한이 꺼져 있어요. 브라우저 설정에서 허용해 주세요");
  if (n === "NotFoundError") return new Error("마이크를 찾을 수 없어요");
  return e instanceof Error ? e : new Error(String(e));
}

// raw=true: 등록 녹음용. 브라우저의 에코·잡음 제거가 목소리 자체를 바꾸므로 끈다.
// 실시간 통역은 스피커 소리가 다시 들어가지 않게 켜 둔다.
export async function startMic(onPcm16k, { raw = false } = {}) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(window.isSecureContext ? "이 브라우저는 마이크를 지원하지 않아요" : "마이크는 https 주소에서만 쓸 수 있어요");
  }
  const ctx = new (AC())(); // 버튼을 누른 순간 만들어야 iOS에서 막히지 않는다
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: !raw, noiseSuppression: !raw, autoGainControl: false },
    });
    if (ctx.state === "suspended") await ctx.resume();
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  } catch (e) {
    stream?.getTracks().forEach((t) => t.stop());
    ctx.close();
    throw micError(e);
  }
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "cap");
  const mute = ctx.createGain();
  mute.gain.value = 0; // Safari는 출력에 연결된 노드만 처리하므로 소리 없이 연결
  const ratio = ctx.sampleRate / 16000;
  let pos = 0;
  node.port.onmessage = (e) => {
    // 선형 보간으로 16 kHz 다운샘플 (청크 경계의 위상 유지)
    const x = e.data, out = [];
    while (pos < x.length) {
      const i = Math.floor(pos), f = pos - i;
      const a = x[i], b = i + 1 < x.length ? x[i + 1] : x[i];
      out.push(a + (b - a) * f);
      pos += ratio;
    }
    pos -= x.length;
    onPcm16k(Float32Array.from(out));
  };
  src.connect(node);
  node.connect(mute).connect(ctx.destination);
  return () => {
    node.port.onmessage = null;
    src.disconnect();
    stream.getTracks().forEach((t) => t.stop());
    ctx.close();
  };
}

export function toInt16(f32) {
  const o = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) o[i] = Math.max(-1, Math.min(1, f32[i])) * 0x7fff;
  return o;
}

export function concatF32(chunks) {
  const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  let o = 0;
  for (const c of chunks) { all.set(c, o); o += c.length; }
  return all;
}

export function encodeWav(f32, sr = 16000) {
  const pcm = toInt16(f32), buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); w(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}

// 0(조용함) ~ 1(큼) 사이 음량 — 화면 표시용
export function levelOf(f32) {
  let s = 0;
  for (let i = 0; i < f32.length; i++) s += f32[i] * f32[i];
  const db = 10 * Math.log10(s / Math.max(1, f32.length) + 1e-12);
  return Math.max(0, Math.min(1, (db + 60) / 45));
}

// 동시통역: 서버가 보내는 내 목소리 PCM 조각(0.24초씩)을 빈틈없이 이어서 재생.
// 처음이거나 조각이 늦게 와서 끊겼을 때만 JITTER 만큼 여유를 두고 다시 시작한다 (계산 시간 흔들림 흡수).
// 100 ms = 2026-12-04 실측(scripts/live_bench.py, n=20)에서 고름: 50 ms 는 소리 도중 멈춤 7/20회, 100 ms 는 3/20회.
// 150 ms 부터는 첫 소리가 늦어져 "말 끝나기 전에 시작" 성공률이 93% → 86% 로 떨어짐 (n=100 기준 계산).
// 12-08 다시 잼 (영어·중국어 × test2·test4, 150번, GPU 혼자): 100 ms 는 소리 도중 멈춘 문장 31% 로 많았고
//   150 ms 면 19% · '말 끝나기 전에 시작' 130 → 128/150 · 가운데 −452 → −402 ms → 150 ms 로 바꿈.
//   200 ms 는 11% · 123/150 · −352 ms. 되돌리려면 이 값만 0.1 로.
const JITTER = 0.15;

// 통역 소리가 나가는 곳 (12-08, 설정 '소리 나가는 곳'). "" = 기본(이어폰·스피커).
// 화상회의 상대에게 들려주려면 BlackHole 같은 가상 오디오 장치를 골라 두고, 회의 앱의 마이크도 그 장치로 바꾼다.
// 효과음(sfx.js)은 따로라서 늘 내 스피커로 나간다. 컴퓨터 크롬·엣지만 됨 (AudioContext.setSinkId)
let SINK = "";
const ctxs = new Set();
export const sinkSupported = () => !!AC() && "setSinkId" in AC().prototype;
const applySink = (ctx) => ctx.setSinkId?.(SINK).catch((e) => console.warn("[audio] 소리 나가는 곳", e));
export function setSink(id) {
  if ((id || "") === SINK) return;
  SINK = id || "";
  ctxs.forEach(applySink);
}
// 이 컴퓨터의 소리 출력 장치 [{ id, label, named }] (기본 장치 제외). 마이크를 허용하기 전에는 이름이 비거나 목록이 빌 수 있음
export async function listSinks() {
  try {
    return (await navigator.mediaDevices.enumerateDevices())
      .filter((d) => d.kind === "audiooutput" && d.deviceId && d.deviceId !== "default")
      .map((d, i) => ({ id: d.deviceId, label: d.label || `출력 장치 ${i + 1}`, named: !!d.label }));
  } catch {
    return [];
  }
}
// 크롬은 마이크를 허용하기 전에는 다른 출력 장치를 숨긴다 (목록이 비거나 이름이 없음)
export const sinksLocked = (list) => !list.length || !list.some((d) => d.named);
// 마이크를 한 번 허용받아 장치 목록이 보이게 함 (마이크는 바로 끔). 허용했으면 true
export async function unlockDevices() {
  try {
    const s = await navigator.mediaDevices.getUserMedia({ audio: true });
    s.getTracks().forEach((t) => t.stop());
    return true;
  } catch (e) {
    console.warn("[audio] 장치 보기", e);
    return false;
  }
}
function newCtx() {
  const ctx = new (AC())();
  ctxs.add(ctx);
  if (SINK) applySink(ctx);
  return ctx;
}

export class PcmPlayer {
  constructor() {
    this.ctx = null;
    this.next = 0;
    this.sr = 22050;
  }
  ensure() {
    if (!this.ctx) this.ctx = newCtx();
    if (this.ctx.state === "suspended") this.ctx.resume();
    return this.ctx;
  }
  push(buf, sink) {
    const ctx = this.ensure();
    const i16 = new Int16Array(buf);
    if (!i16.length) return;
    const ab = ctx.createBuffer(1, i16.length, this.sr);
    const f = ab.getChannelData(0);
    for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 32768;
    sink?.push(f.slice());
    const src = ctx.createBufferSource();
    src.buffer = ab;
    src.connect(ctx.destination);
    if (this.next < ctx.currentTime) this.next = ctx.currentTime + JITTER;
    src.start(this.next);
    this.next += ab.duration;
  }
  isPlaying() {
    return !!this.ctx && this.ctx.currentTime < this.next;
  }
}

// 서버에서 오는 WAV 청크를 끊김 없이 이어서 재생
export class Player {
  constructor() {
    this.ctx = null;
    this.next = 0;
    this.chain = Promise.resolve();
    this.htmlPlaying = false;
    this.el = null;
  }
  ensure() {
    if (!this.ctx) this.ctx = newCtx();
    if (this.ctx.state === "suspended") this.ctx.resume();
    return this.ctx;
  }
  rate() {
    return this.ctx ? this.ctx.sampleRate : 24000;
  }
  isPlaying() {
    return this.htmlPlaying || (!!this.ctx && this.ctx.currentTime < this.next + 0.25);
  }
  enqueue(buf, sink) {
    this.chain = this.chain
      .then(async () => {
        const ctx = this.ensure();
        const ab = await ctx.decodeAudioData(buf.slice(0));
        sink?.push(ab.getChannelData(0).slice());
        const src = ctx.createBufferSource();
        src.buffer = ab;
        src.connect(ctx.destination);
        const at = Math.max(this.next, ctx.currentTime + 0.03);
        src.start(at);
        this.next = at + ab.duration;
      })
      .catch((e) => console.warn("[audio]", e));
  }
  after(fn) {
    this.chain = this.chain.then(fn).catch((e) => console.warn("[audio]", e));
  }
  playUrl(url) {
    this.stopHtml();
    const a = new Audio(url);
    if (SINK) a.setSinkId?.(SINK).catch(() => {});
    this.el = a;
    this.htmlPlaying = true;
    const off = () => { if (this.el === a) this.htmlPlaying = false; };
    a.onended = a.onpause = a.onerror = off;
    a.play().catch(off);
    return a;
  }
  stopHtml() {
    if (this.el) { this.el.pause(); this.el = null; }
    this.htmlPlaying = false;
  }
}
