// 메인 번역기. 대화 말풍선으로 보여 준다. 통역 방식 두 가지:
//   동시통역(state.mode "sim"): 마이크 → 서버 /ws/live (Gemini Live 통역 → 내 목소리 변환) → 말하는 도중에 영어 재생
//   문장 단위(state.mode "turn"): 마이크 → 서버 /ws (VAD·STT·감정·번역·XTTS) → 말이 끝나면 영어 재생
// 설정에 다녀와도 대화와 연결이 유지되도록 화면 요소(root)를 한 번만 만들어 다시 붙인다.
import { state, update, subscribe } from "../store.js";
import { api, learnOn } from "../api.js";
import { startMic, toInt16, concatF32, encodeWav, levelOf, Player, PcmPlayer, listSinks, setSink, sinkSupported, sinksLocked, unlockDevices } from "../audio.js";
import { EMO, EMOS, emoName } from "../emo.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { avColor, esc, h, sheet, sign, toast } from "../ui.js";
import { tuneLeft, voiceLabel, voiceSheet } from "./voices.js";
import { levelMini, miniSupported, miniWin, openMini, refreshOut, updateMini } from "../mini.js";

const SKIP_MS = 300; // 시작 효과음이 마이크로 들어가지 않게 처음 0.3초는 보내지 않는다

const SIM_GAP_MS = 1200; // 동시통역: 영어가 나온 뒤 이만큼 조용하다가 새 한국어가 들리면 새 말풍선
const SIM_TAIL_MS = 8000; // 정지 버튼을 눌러도 마지막 문장 통역이 끝날 때까지 연결 유지
const SIM_SILENT = 100;   // Int16 최댓값이 이보다 작으면 무음 조각 (약 0.3%)
const SIM_HOLD_MS = 1000; // 영어가 끝난 뒤 이만큼까지만 무음을 이어 재생
// 동시통역 목표 언어 (서버 /ws/live?lang=, app/live.py LANGS 와 같게). 문장 단위(XTTS)는 영어만
const LANG = {
  en: { name: "영어", hello: "Hello!" },
  zh: { name: "중국어", hello: "你好！" },
  ja: { name: "일본어", hello: "こんにちは！" },
  es: { name: "스페인어", hello: "¡Hola!" },
  fr: { name: "프랑스어", hello: "Bonjour !" },
  de: { name: "독일어", hello: "Hallo!" },
};

const player = new Player();
const simPlayer = new PcmPlayer();
const S = { conn: null, sampleConn: null, stopMic: null, live: false, starting: false, cur: null, turns: new Map(), status: "idle",
  sim: false, simTurn: null, simId: 100000, simLoudAt: 0 };
const isSim = () => state.plain || state.mode !== "turn";   // 평문 모드는 동시통역만 (문장 단위는 감정 넣는 XTTS)
const playing = () => (S.sim ? simPlayer.isPlaying() : player.isPlaying());
const tl = () => (isSim() && LANG[state.lang]) || LANG.en;   // 지금 통역할 언어
let root = null, ctxRef = null, lvl = 0, raf = 0, rafWin = window, lastCfg = "";
let cap = { ko: "", en: "" };   // 마지막 자막 (떠 있는 작은 창에 보여 줌)
let srcLang = "";                // 말한 언어 (Gemini 가 알아내 서버가 보내 줌, 12-08). "" = 아직 모름
// 말한 언어 이름: 자주 쓰는 것은 직접, 나머지는 브라우저가 아는 이름 (예: vi → 베트남어)
const NAMES = { ko: "한국어", en: "영어", zh: "중국어", ja: "일본어", es: "스페인어", fr: "프랑스어", de: "독일어" };
function langName(code) {
  if (!code) return "자동 감지";
  const base = code.split("-")[0].toLowerCase();
  if (NAMES[base]) return NAMES[base];
  try { return new Intl.DisplayNames(["ko"], { type: "language" }).of(code) || code; } catch { return code; }
}
const srcName = () => (isSim() ? langName(srcLang) : "한국어");   // 문장 단위는 한국어만
// 지금 목소리를 서버가 아직 맞추는 중인지 ('목소리 만들기' 뒤 약 4분). 다 맞추기 전에는 통역을 시작하지 않는다
let tune = { name: "", ready: true, timer: 0 };

const STATUS = {
  idle: "눌러서 시작", connecting: "연결하는 중…", listening: "듣고 있어요", speaking: "말하는 중…",
  working: "번역하는 중…", playing: "영어로 말하는 중",
};

export const isLive = () => S.live;

export function render(view, ctx) {
  ctxRef = ctx;
  setSink(state.sink);   // 설정 '소리 나가는 곳'
  if (!root) root = build();
  view.appendChild(root);
  sync();
  checkTune();
  document.body.classList.add("has-dock");
  requestAnimationFrame(() => scrollEnd(false));
}

export function leave() {
  document.body.classList.remove("has-dock");
}

function build() {
  const el = h(`<div class="live">
    <header class="appbar">
      <span class="avatar"></span>
      <button class="appbar-who" data-act="voice" aria-label="목소리 바꾸기"><b class="who-name"></b><small><span class="who-voice"></span>${icon("chevDown")}</small></button>
      <span class="spacer"></span>
      <button class="mode-pill" data-act="mode" aria-label="통역 방식 바꾸기"></button>
      <span class="demo-pill demo-only">데모</span>
      <button class="icon-btn" data-act="mini" aria-label="작은 창으로 띄우기" title="작은 창으로 띄우기">${icon("pip")}</button>
      <button class="icon-btn" data-act="home" aria-label="기능 고르기 (영상 더빙)" title="기능 고르기 (영상 더빙)">${icon("home")}</button>
      <button class="icon-btn" data-act="settings" aria-label="설정">${icon("gear")}</button>
    </header>
    <div class="banner-slot"></div>
    <div class="tune-slot"></div>
    <div class="sink-slot"></div>
    <div class="live-empty">
      <div class="hello" aria-hidden="true">
        <span class="hb ko">안녕하세요!</span>
        <span class="hb en">${icon("speaker")}<span class="hb-text">Hello!</span></span>
      </div>
      <h2 class="say-h">말해 보세요</h2>
      <p class="how"></p>
      <ul class="tips">
        <li>${icon("headphones")}<span class="tip-ear"></span></li>
        <li>${icon("timer")}<span class="tip-time"></span></li>
      </ul>
      <button class="btn ghost demo-only" data-act="sample">샘플 문장으로 해 보기</button>
    </div>
    <div class="turns" aria-live="polite"></div>
    <div class="dock">
      <div class="dock-status" data-k="idle"><span class="dot"></span><span class="st">${STATUS.idle}</span></div>
      <button class="chip-btn" data-act="emo"><small>감정</small><b class="emo-val">자동</b></button>
      <button class="chip-btn" data-act="lang" aria-label="통역 언어 바꾸기"><small>통역 언어</small><b class="lang-val">영어</b></button>
      <button class="mic" data-act="mic" aria-label="통역 시작">${icon("mic")}</button>
      <button class="chip-btn" data-act="transfer"><small>감정 반영</small><b class="tr-val">켬</b></button>
    </div>
  </div>`);
  el.querySelector('[data-act="mini"]').hidden = !miniSupported();   // 컴퓨터 크롬·엣지만
  el.addEventListener("click", onClick);
  subscribe(() => { sync(); sendConfig(); if (state.profile !== tune.name) checkTune(); });
  return el;
}

function onClick(e) {
  const b = e.target.closest("[data-act]");
  if (!b) return;
  const act = b.dataset.act;
  if (act === "mic") toggle();
  else if (act === "mode") {
    if (S.live || S.starting) return toast("통역을 멈춘 뒤에 방식을 바꿀 수 있어요");
    if (state.plain) return toast("평문 모드에서는 동시통역만 써요. 설정에서 평문 모드를 끄면 바꿀 수 있어요");
    update({ mode: isSim() ? "turn" : "sim" });
    toast(isSim() ? `동시통역: 말하는 도중에 내 목소리 ${tl().name}가 함께 나와요`
      : `문장 단위: 말을 마치면 감정까지 담아 영어로 말해요${state.lang !== "en" ? " (문장 단위는 영어만)" : ""}`);
  } else if (act === "lang") {
    if (S.starting) return toast("연결이 끝난 뒤에 언어를 바꿀 수 있어요");
    langSheet();
  } else if (act === "mini") mini();
  else if (act === "settings") ctxRef.go("settings");
  else if (act === "sink-default") sinkDefault();
  else if (act === "home") { if (S.live || S.starting) toast("통역을 멈춘 뒤에 기능을 바꿀 수 있어요"); else ctxRef.go("home"); }
  else if (act === "voice") { if (!S.live) voiceSheet(ctxRef); else toast("통역을 멈춘 뒤에 목소리를 바꿀 수 있어요"); }
  else if (act === "sample") sample();
  else if (act === "emo") emoSheet();
  else if (act === "transfer") {
    update({ transfer: !state.transfer });
    toast(state.transfer ? "감정·운율 반영을 켰어요" : "감정 반영 끔: 평온한 목소리로만 말해요 (비교용)");
  } else if (act === "replay") replay(+b.closest(".turn").dataset.id);
  else if (act === "more") {
    const m = b.nextElementSibling;
    m.hidden = !m.hidden;
    b.classList.toggle("open", !m.hidden);
  }
}

function sync() {
  if (!root) return;
  const has = !!state.profile;
  // 왼쪽 위 = 지금 통역에 쓰는 목소리 (목소리 고르기 시트의 동그라미·이름과 같게). 사용자 이름은 설정에 있다.
  const pv = (ctxRef?.profiles || []).find((p) => p.name === state.profile);
  const av = root.querySelector(".avatar");
  av.innerHTML = !has ? "?" : pv?.preset ? icon("speaker") : esc([...state.profile][0]);
  av.style.setProperty("--av", avColor(state.profile || state.name));
  root.querySelector(".who-name").textContent = has ? voiceLabel(state.profile, ctxRef?.profiles) : "목소리 없음";
  const kind = !has ? "목소리를 골라 주세요" : pv?.preset ? "기본 목소리" : state.profile === state.voice ? "내 녹음" : "지금 목소리";
  const L = tl();
  STATUS.playing = `${L.name}로 말하는 중`;
  root.querySelector(".who-voice").textContent = `${kind} · ${srcName()} → ${L.name}`;
  root.querySelector(".lang-val").textContent = L.name;
  root.querySelector(".hb-text").textContent = L.hello;
  updateMini();
  if (S.status === "playing") setStatus("playing");
  root.querySelector(".live-empty").hidden = S.turns.size > 0;
  const sim = isSim();
  root.classList.toggle("sim", sim);
  const pill = root.querySelector(".mode-pill");
  pill.classList.toggle("turn", !sim);
  pill.innerHTML = sim ? `${icon("wave")}${state.plain ? "평문 동시통역" : "동시통역"}` : `${icon("timer")}문장 단위`;
  root.querySelector(".say-h").textContent = sim ? "말해 보세요" : "한국어로 말해 보세요";
  root.querySelector(".how").innerHTML = sim
    ? `어느 나라 말이든 말하는 <b>도중에</b> <b>내 목소리</b> ${L.name}가 함께 나와요.`
    : "말을 마치고 잠깐 멈추면 <b>내 목소리</b>로 영어가 나와요.";
  root.querySelector(".tip-ear").innerHTML = sim
    ? `<b>이어폰을 꼭</b> 쓰세요. ${L.name} 소리가 마이크로 들어가면 그것까지 다시 통역해요`
    : "이어폰을 쓰면 번역된 소리가 마이크로 다시 들어가지 않아요";
  root.querySelector(".tip-time").innerHTML = sim
    ? "멈추지 않아도 돼요. <b>구절 단위</b>로 바로바로 통역해요"
    : "말을 마치고 <b>0.6초</b> 멈추면 번역이 시작돼요";
  paintSink();
  root.querySelector(".emo-val").textContent = state.emotion ? emoName(state.emotion) : "자동";
  root.querySelector(".tr-val").textContent = state.transfer ? "켬" : "끔";
  root.querySelector('[data-act="transfer"]').classList.toggle("off", !state.transfer);
  root.querySelector('[data-act="emo"]').classList.toggle("set", !!state.emotion);
  const mic = root.querySelector(".mic");
  mic.classList.toggle("on", S.live);
  mic.innerHTML = icon(S.live ? "stop" : "mic");
  mic.setAttribute("aria-label", S.live ? "통역 정지" : "통역 시작");
  mic.disabled = !has;
  mic.classList.toggle("wait", has && !tuneReady());
  document.body.classList.toggle("is-live", S.live);
}

// ---------- 통역 소리가 나가는 곳 ----------
// 12-08 test8: 서버는 내 목소리를 다 보냈는데 "소리가 안 나" → 설정에서 BlackHole(가상 장치, 화상회의용)을 골라 두면
// 내 귀에는 아무것도 안 들린다. 기본이 아닌 곳으로 나갈 때는 번역기 화면에 늘 보이고, 한 번에 기본으로 되돌릴 수 있게.
const sinkName = () => state.sinkLabel || "다른 출력 장치";
const sinkVirtual = () => /blackhole|virtual|loopback|soundflower|vb-cable/i.test(state.sinkLabel || "");

function paintSink() {
  const slot = root?.querySelector(".sink-slot");
  if (!slot) return;
  const on = !!state.sink && sinkSupported();
  const html = !on ? "" : `<div class="sink-note${sinkVirtual() ? " warn" : ""}" role="status">
      <span class="banner-ico">${icon("speaker")}</span>
      <div class="banner-text"><b>통역 소리 → ${esc(sinkName())}</b>
        <small>${sinkVirtual() ? "화상회의로 보내는 가상 장치라 내 귀에는 안 들려요" : "기본 스피커·이어폰이 아닌 곳으로 나가요"}</small></div>
      <button class="btn sm ghost" data-act="sink-default">기본으로</button>
    </div>`;
  if (slot.innerHTML !== html) slot.innerHTML = html;
}

function sinkDefault() {
  setSink("");
  update({ sink: "", sinkLabel: "" });
  toast("통역 소리를 기본 스피커·이어폰으로 내보내요", "ok");
}

// ---------- 목소리 맞추는 중 ----------
const tuneReady = () => tune.ready || tune.name !== state.profile;

async function checkTune() {
  const name = state.profile;
  clearTimeout(tune.timer);
  if (!name) {
    tune = { name, ready: true, timer: 0 };
    return paintTune();
  }
  let t;
  try { t = await api().voiceReady(name); } catch { t = { ready: true }; }   // 이 기능이 없는 예전 서버는 그냥 씀
  if (name !== state.profile) return;                                         // 그 사이 목소리를 바꿈
  const waited = tune.name === name && !tune.ready;
  tune = { name, ready: !!t.ready, info: t, timer: 0 };
  paintTune();
  if (t.status === "failed") return;                                         // 여러 번 실패 → 다시 녹음해야 함 (더 안 물어봄)
  if (!t.ready) {
    if (root?.isConnected) tune.timer = setTimeout(checkTune, 4000);         // 이 화면에 있을 때만 다시 물어봄
  } else if (waited) {
    toast("목소리를 다 맞췄어요! 이제 통역할 수 있어요");
    sfx("complete");
  }
}

function paintTune() {
  if (!root) return;
  const busy = !tuneReady();
  const t = tune.info || {};
  const pct = Math.max(4, Math.min(95, Math.round((100 * (t.elapsed_s || 0)) / (t.expected_s || 240))));
  const failed = t.status === "failed";   // 서버가 여러 번 맞추다 실패 → 맞추기 전 목소리로 쓰지 않고 다시 녹음
  root.querySelector(".tune-slot").innerHTML = busy && failed ? `<div class="tune-banner" role="status">
      <span class="banner-ico">${icon("wave")}</span>
      <div class="banner-text"><b>목소리를 맞추지 못했어요</b><small>${esc(t.message || "목소리 만들기에서 다시 녹음해 주세요")}</small></div>
    </div>` : busy ? `<div class="tune-banner" role="status">
      <span class="banner-ico">${icon("wave")}</span>
      <div class="banner-text"><b>목소리를 맞추는 중이에요</b><small>${tuneLeft(t)} · 다 맞추면 통역할 수 있어요</small>
        <div class="progress"><i style="width:${pct}%"></i></div></div>
    </div>` : "";
  sync();
}

function setStatus(k) {
  S.status = k;
  updateMini();
  if (!root) return;
  const d = root.querySelector(".dock-status");
  d.dataset.k = k;
  d.querySelector(".st").textContent = STATUS[k];
}

const cfg = () => ({
  profile: state.profile || null, transfer: state.transfer, evaluate: state.evaluate,
  stream: state.stream, emotion: state.emotion || null,
  learn: learnOn(), owner: state.voice || null,   // 문장 단위에서도 쓸수록 닮아 가기 (12-06)
});

function sendConfig(force = false) {
  const c = cfg(), s = JSON.stringify(c);
  if (!force && s === lastCfg) return;
  lastCfg = s;
  S.conn?.config(c);
  S.sampleConn?.config(c);
}

// ---------- 시작 / 정지 ----------
async function toggle() {
  if (S.live) return stop();
  if (S.starting) return; // 연결·마이크 켜는 중에는 다시 누르지 않게
  if (!state.profile) return toast("먼저 목소리를 등록해 주세요", "error");
  if (!tuneReady()) return toast(tune.info?.status === "failed" ? tune.info.message
    : `아직 목소리를 맞추는 중이에요. ${tuneLeft(tune.info || {})}`);
  S.starting = true;
  try { await (isSim() ? startSim() : start()); } finally { S.starting = false; }
}

// 동시통역: 연결(서버가 Gemini·목소리 변환 준비) → 마이크를 40 ms 단위로 계속 보냄.
// 문장 단위와 달리 영어가 나오는 동안에도 마이크를 보낸다 (동시에 말하고 듣는 것이 목적 → 이어폰 필요).
async function startSim() {
  simPlayer.ensure(); // 버튼을 누른 순간에 소리 재생을 허용받는다
  if (state.sink && sinkSupported()) toast(sinkVirtual()   // 내 귀로 안 나가는 걸 시작할 때 한 번 더 알림
    ? `통역 소리가 ${sinkName()}(으)로 나가서 내 귀에는 안 들려요. 들으려면 위쪽 '기본으로'`
    : `통역 소리가 ${sinkName()}(으)로 나가요`);
  srcLang = "";       // 새로 시작하면 말한 언어를 다시 알아냄
  sfx("recStart");
  setStatus("connecting");
  // 마이크도 버튼을 누른 순간에 켠다 (아이폰은 누른 순간이 지나서 만든 오디오를 막을 수 있음).
  // 서버가 준비될 때까지 들어온 소리는 버린다 (시작 효과음이 마이크로 들어가는 것도 함께 막힘).
  let conn, open = false, acc = [], n = 0;
  const micP = startMic((f) => {
    lvl = Math.max(lvl, levelOf(f));
    if (!open) return;
    acc.push(f);
    n += f.length;
    if (n >= 640) { // 40 ms 단위 전송 (짧을수록 통역이 빨리 시작)
      conn.send(toInt16(concatF32(acc)).buffer);
      acc = []; n = 0;
    }
  });
  micP.catch(() => {}); // 마이크 실패는 아래에서 처리 (그 전에 '처리 안 된 오류' 경고가 뜨지 않게)
  const fail = (msg) => {
    conn?.close();
    micP.then((stopMic) => stopMic()).catch(() => {});
    S.conn = null;
    S.sim = false;
    setStatus("idle");
    sfx("wrong");
    toast(msg, "error");
  };
  try {
    conn = api().connectSim({
      onMessage: onSimMessage, onPcm,
      onClose: () => {
        if (S.conn === conn && S.live) { stop(); toast("서버 연결이 끊겼어요", "error"); }
      },
    });
    const r = await conn.ready;
    simPlayer.sr = r.sr || 22050;
  } catch (e) {
    return fail(e.message || "동시통역 서버에 연결할 수 없어요");
  }
  try {
    S.stopMic = await micP;
  } catch (e) {
    return fail(e.message);
  }
  S.conn = conn;
  S.sim = true;
  S.simTurn = null;
  open = true;
  S.live = true;
  setStatus("listening");
  sync();
  loop();
}

async function start() {
  player.ensure(); // 버튼을 누른 순간에 소리 재생을 허용받는다
  const tClick = performance.now();
  sfx("recStart");
  setStatus("connecting");
  let conn;
  try {
    conn = api().connectLive({
      onMessage, onAudio,
      onClose: () => {
        if (S.conn === conn && S.live) { stop(); toast("서버 연결이 끊겼어요", "error"); }
      },
    });
    await conn.ready;
  } catch (e) {
    setStatus("idle");
    sfx("wrong");
    return toast(e.message || "서버에 연결할 수 없어요", "error");
  }
  S.conn = conn;
  sendConfig(true);
  let acc = [], n = 0;
  try {
    S.stopMic = await startMic((f) => {
      if (performance.now() - tClick < SKIP_MS) return;
      lvl = Math.max(lvl, levelOf(f));
      if (player.isPlaying()) return; // 재생 중에는 보내지 않음 (내 영어 음성이 다시 들어가는 것 방지)
      acc.push(f);
      n += f.length;
      if (n >= 1600) { // 100 ms 단위 전송
        conn.send(toInt16(concatF32(acc)).buffer);
        acc = []; n = 0;
      }
    });
  } catch (e) {
    conn.close();
    S.conn = null;
    setStatus("idle");
    if (state.demo) { toast("데모: 마이크 없이 샘플 문장으로 보여 줄게요"); return sample(); }
    sfx("wrong");
    return toast(e.message, "error");
  }
  S.live = true;
  setStatus("listening");
  sync();
  loop();
}

function stop() {
  S.stopMic?.();
  S.stopMic = null;
  S.live = false;
  sfx("recStop"); // 마이크를 끈 뒤에 소리를 낸다
  const c = S.conn;
  S.conn = null;
  if (c && S.sim) { c.stop(); setTimeout(() => c.close(), SIM_TAIL_MS); } // 마지막 문장 통역은 마저 받기
  else if (c) { c.flush(); setTimeout(() => c.close(), 15000); } // 말하던 마지막 문장은 마저 처리
  S.sim = false;
  if (root) root.style.setProperty("--lvl", 0);
  setStatus(S.status === "working" ? "working" : "idle");
  sync();
}
export const stopLive = () => S.live && stop();

// 화면 갱신(마이크 크기 · 말하는 중 표시). 작은 창이 떠 있으면 그 창의 화면 주기로 돈다:
// 원래 탭이 다른 앱에 가려지면 탭의 requestAnimationFrame 이 멈추기 때문
function loop() {
  try { rafWin.cancelAnimationFrame(raf); } catch { /* 닫힌 작은 창 */ }
  const tick = () => {
    if (!S.live) return;
    root.style.setProperty("--lvl", lvl.toFixed(3));
    levelMini(lvl);
    lvl *= 0.85;
    const on = playing();
    if (on && S.status !== "playing") setStatus("playing");
    else if (!on && S.status === "playing") setStatus("listening");
    rafWin = miniWin() || window;
    raf = rafWin.requestAnimationFrame(tick);
  };
  tick();
}

// ---------- 떠 있는 작은 창 ----------
function mini() {
  openMini({
    view: () => ({
      status: S.status, statusText: STATUS[S.status], live: S.live, lang: tl().name, src: srcName(), ko: cap.ko, en: cap.en,
      voice: state.profile ? voiceLabel(state.profile, ctxRef?.profiles) : "목소리 없음",
    }),
    langs: () => (isSim() ? Object.entries(LANG).map(([k, L]) => [k, L.name]) : [["en", LANG.en.name]]),
    cur: () => (isSim() && LANG[state.lang] ? state.lang : "en"),
    onToggle: toggle,
    onLang: setLang,
    sinks: async () => (sinkSupported() ? listSinks() : null),
    curSink: () => state.sink,
    locked: sinksLocked,
    findSinks: unlockDevices,
    onSink: (id, label) => {                       // 설정 › 소리 › '통역 소리가 나가는 곳'과 같은 값
      setSink(id);                                 // 먼저 바꾸고 저장 (저장하면 화면이 바로 다시 그려짐)
      update({ sink: id, sinkLabel: label });
    },
    onClose: () => { if (S.live) loop(); },
  }).then(async () => {
    if (S.live) loop();
    // 새 서버 주소에서는 크롬이 마이크를 허용받기 전까지 BlackHole 같은 출력 장치를 숨김.
    // 허용 창은 원래 탭에만 뜨니, 사용자가 이 탭을 보고 있는 지금(작은 창을 막 띄운 때) 미리 물어 둠 (12-09)
    if (sinkSupported() && sinksLocked(await listSinks()) && await unlockDevices()) refreshOut();
  })
    .catch((e) => toast(`작은 창을 띄우지 못했어요: ${e.message || e}`, "error"));
}

// ---------- 데모 샘플 ----------
function sample() {
  if (!state.demo) return;
  if (!S.sampleConn) {
    S.sampleConn = api().connectLive({ onMessage, onAudio });
    S.sampleConn.config(cfg());
  }
  S.sampleConn.sample();
}
export function demoSamples(n) {
  for (let i = 0; i < n; i++) setTimeout(sample, i * 300);
}

function langSheet() {
  const cur = LANG[state.lang] ? state.lang : "en";
  const s = sheet(`
    <h3 class="sheet-title">어느 나라 말로 통역할까요?</h3>
    <p class="sheet-sub">어느 나라 말로 말해도 알아듣고, 고른 언어가 내 목소리로 나와요. 통역 중에도 바꿀 수 있어요.</p>
    <div class="choices">${Object.entries(LANG).map(([v, L]) => `
      <button class="choice ${cur === v ? "on" : ""}" data-v="${v}">
        <span class="choice-main"><b>${L.name}</b><span class="choice-sub">${esc(L.hello)}</span></span>
        ${cur === v ? `<span class="choice-check">${icon("check")}</span>` : ""}
      </button>`).join("")}</div>`);
  s.el.addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    s.close();
    setLang(b.dataset.v);
  });
}

// 통역 언어 바꾸기 (큰 화면 · 작은 창 같이 씀). 통역 중이면 서버가 Gemini 연결만 새 언어로 바꿔 끼움 (12-08):
// 마이크 · 목소리 변환은 그대로, 보통 1초 안. 바꾸는 동안 한 말도 새 언어로 통역됨. 바꿨으면(또는 바꾸는 중) true
function setLang(v) {
  if (!LANG[v]) return false;
  if (S.starting) { toast("연결이 끝난 뒤에 언어를 바꿀 수 있어요"); return false; }
  if (v === (LANG[state.lang] ? state.lang : "en")) return true;
  update({ lang: v });
  if (S.live && S.sim && S.conn?.lang) {
    S.conn.lang(v);
    toast(`${LANG[v].name}로 바꾸는 중…`);
  } else toast(`이제 ${LANG[v].name}로 통역해요`);
  return true;
}

function emoSheet() {
  const opts = [["", "자동 인식"], ...EMOS.map((e) => [e, emoName(e)])];
  const s = sheet(`
    <h3 class="sheet-title">감정을 직접 고를까요?</h3>
    <p class="sheet-sub">인식이 틀릴 때 시연용으로 고정해요. 보통은 자동이 좋아요.</p>
    <div class="choices">${opts.map(([v, label]) => `
      <button class="choice ${state.emotion === v ? "on" : ""}" data-v="${v}">
        ${v ? `<span class="emo-dot c-${EMO[v].color}">${icon("face_" + v)}</span>` : `<span class="emo-dot c-gray">${icon("refresh")}</span>`}
        <span class="choice-main"><b>${label}</b></span>
        ${state.emotion === v ? `<span class="choice-check">${icon("check")}</span>` : ""}
      </button>`).join("")}</div>`);
  s.el.addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    update({ emotion: b.dataset.v });
    s.close();
  });
}

// ---------- 서버 메시지 ----------
function onMessage(m) {
  switch (m.type) {
    case "vad":
      if (S.live && S.status !== "working") setStatus(m.speech ? "speaking" : "listening");
      break;
    case "processing": processing(m); break;
    case "meta": S.cur = { id: m.id, stream: true, chunks: [] }; fill(m); break;
    case "result": S.cur = { id: m.id, stream: false }; fill(m); setStatus(S.live ? "listening" : "idle"); break;
    case "done": done(m); break;
    case "error": error(m); break;
    case "empty": remove(m.id); setStatus(S.live ? "listening" : "idle"); break;
    case "demo-speak": demoSpeak(m); break;
  }
}

function onAudio(buf) {
  const c = S.cur;
  if (!c) return;
  if (!c.stream) {
    const url = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
    setUrl(c.id, url);
    player.playUrl(url);
    return;
  }
  player.enqueue(buf, c.chunks);
}

// ---------- 동시통역 메시지 ----------
// Gemini 는 한국어 인식(ko)·영어 번역(en) 자막을 조금씩 보내고, 소리는 따로 조각으로 온다.
// 영어가 나온 뒤 SIM_GAP_MS 넘게 조용하다가 새 한국어가 들리면 새 말풍선을 시작한다.
function simTurn(newSpeech = false) {
  const now = performance.now();
  let t = S.simTurn;
  if (!t || (newSpeech && t.en && now - t.lastAt > SIM_GAP_MS)) {
    const id = ++S.simId;
    const el = h(`<article class="turn sim-turn" data-id="${id}">
      <div class="me"><div class="bubble"><span class="ko muted">${icon("mic")} 듣는 중…</span></div></div>
      <div class="bot"><span class="emo-dot bot-avatar c-blue">${icon("wave")}</span>
        <div class="bubble c-blue">
          <div class="en-row">
            <button class="say-btn" data-act="replay" aria-label="다시 듣기" disabled>${icon("speaker")}</button>
            <p class="en"><span class="typing"><i></i><i></i><i></i></span></p>
          </div>
          <div class="chips"><span class="chip">${icon("wave")}동시통역 · ${tl().name} · 내 목소리</span></div>
        </div></div>
    </article>`);
    root.querySelector(".turns").appendChild(el);
    t = { id, el, ko: "", en: "", chunks: [], url: null, urlTimer: 0, lastAt: now };
    S.turns.set(id, t);
    S.simTurn = t;
    cap = { ko: "", en: "" };
    sync();
  }
  t.lastAt = now;
  return t;
}

function onSimMessage(m) {
  if (m.type === "ko" || m.type === "en") {
    const t = simTurn(m.type === "ko");
    t[m.type] += m.text;
    const sel = m.type === "ko" ? ".me .ko" : ".bot .en";
    const node = t.el.querySelector(sel);
    node.classList.remove("muted");
    node.textContent = t[m.type].trim();
    cap = { ko: t.ko.trim(), en: t.en.trim() };
    updateMini();
    scrollEnd();
  } else if (m.type === "src") {        // 말한 언어가 바뀜 (영어로 말하면 '영어 → 중국어')
    srcLang = m.lang || "";
    sync();
  } else if (m.type === "lang") {       // 통역 중 언어 바꾸기 결과
    if (!m.ok) {
      if (LANG[m.lang]) update({ lang: m.lang });          // 서버가 아직 쓰는 언어로 되돌림
      toast(m.message || "언어를 바꾸지 못했어요", "error");
      return;
    }
    const t = S.simTurn;                                    // 다음 말은 새 말풍선 (새 언어 표시)
    if (t && (t.ko || t.en)) {
      if (!t.en) {
        const en = t.el.querySelector(".en");
        en.classList.add("muted");
        en.textContent = "언어를 바꾸느라 이 말은 통역하지 않았어요";
      }
      S.simTurn = null;
    }
    if (m.ms) toast(`이제 ${LANG[m.lang]?.name || m.lang}로 통역해요`);
  } else if (m.type === "error") {
    toast(m.message, "error");
  }
}

// Gemini 는 마이크 소리를 받는 동안 영어가 없을 때도 무음 조각을 계속 보낸다.
// 영어가 끝나고 SIM_HOLD_MS 넘게 이어지는 무음은 버린다 (말 사이 짧은 쉼은 살림).
// 안 버리면: 상태가 계속 '말하는 중' · 다시 듣기 버튼이 안 켜짐 · 새 말풍선이 안 생김
function onPcm(buf) {
  const i16 = new Int16Array(buf);
  let peak = 0;
  for (let i = 0; i < i16.length; i++) { const v = Math.abs(i16[i]); if (v > peak) peak = v; }
  const now = performance.now();
  if (peak > SIM_SILENT) S.simLoudAt = now;
  else if (now - S.simLoudAt > SIM_HOLD_MS) return;
  const t = simTurn();
  simPlayer.push(buf, t.chunks);
  // 소리가 잠시 안 오면 이 말풍선의 '다시 듣기'용 파일을 만든다
  clearTimeout(t.urlTimer);
  t.urlTimer = setTimeout(() => {
    if (t.chunks.length) setUrl(t.id, URL.createObjectURL(encodeWav(concatF32(t.chunks), simPlayer.sr)));
  }, 1500);
}

function turn(id) {
  let t = S.turns.get(id);
  if (!t) {
    const el = h(`<article class="turn" data-id="${id}">
      <div class="me"><div class="bubble"><span class="ko muted">…</span></div></div>
      <div class="bot"><span class="emo-dot bot-avatar c-gray">${icon("face_neutral")}</span>
        <div class="bubble"><div class="typing"><i></i><i></i><i></i></div></div></div>
    </article>`);
    root.querySelector(".turns").appendChild(el);
    t = { id, el, meta: null, url: null, text: "" };
    S.turns.set(id, t);
    sync();
  }
  return t;
}

function processing(m) {
  const t = turn(m.id);
  t.el.querySelector(".me .bubble").innerHTML = `<span class="ko muted">${icon("mic")} ${m.seconds}초 말함 · 받아 적는 중</span>`;
  setStatus("working");
  scrollEnd();
}

const pct = (v) => Math.round((v || 0) * 100);
const sec = (ms) => (ms == null ? "…" : (ms / 1000).toFixed(1) + "초");

function fill(m) {
  const t = turn(m.id);
  t.meta = m;
  cap = { ko: m.text || "", en: m.translation || "" };
  updateMini();
  const emo = EMO[m.emotion] ? m.emotion : "neutral";
  const color = EMO[emo].color;
  t.el.querySelector(".me .bubble").innerHTML = `<span class="ko">${esc(m.text)}</span>`;
  t.el.querySelector(".bot-avatar").outerHTML = `<span class="emo-dot bot-avatar c-${color}">${icon("face_" + emo)}</span>`;
  t.el.querySelector(".bot .bubble").outerHTML = `
    <div class="bubble c-${color}">
      <div class="en-row">
        <button class="say-btn" data-act="replay" aria-label="다시 듣기" ${t.url ? "" : "disabled"}>${icon("speaker")}</button>
        <p class="en">${esc(m.translation)}</p>
      </div>
      <div class="chips">
        <span class="emo-chip c-${color}">${icon("face_" + emo)}${emoName(emo)} ${pct(m.confidence)}%</span>
        ${m.emotion_transfer === false ? `<span class="chip">감정 반영 끔</span>` : ""}
        <span class="chip t-first">${icon("timer")}${sec(m.timings?.first_audio_ms)}</span>
      </div>
      <button class="more-btn" data-act="more">자세히 보기 ${icon("chevDown")}</button>
      <div class="more" hidden>${details(m)}</div>
    </div>`;
  scrollEnd();
}

function details(m) {
  const d = m.delta || {}, t = m.timings || {}, sc = m.scores || {};
  const bars = EMOS.map((e) => `
    <div class="bar-row"><span>${emoName(e)}</span><div class="bar"><i class="c-${EMO[e].color}" style="width:${pct(sc[e])}%"></i></div><b>${pct(sc[e])}%</b></div>`).join("");
  const tr = m.translator ? ` (${esc(String(m.translator).replace("gemini-", ""))})` : "";
  const steps = [
    ["받아 적기", t.stt_ms], ["감정 분석", t.prosody_ms], ["번역" + tr, t.translate_ms], ["음성 합성", t.tts_ms], ["보정", t.post_ms],
  ].filter(([, v]) => v != null).map(([k, v]) => `<span>${k} <b>${v}ms</b></span>`).join("");
  return `
    <h4>감정 확률</h4>${bars}
    <h4>평소 내 목소리와 비교</h4>
    <div class="deltas">
      <div><small>높이</small><b>${sign(d.pitch_st)}<em>반음</em></b></div>
      <div><small>억양 폭</small><b>×${Number(d.pitch_var ?? 1).toFixed(2)}</b></div>
      <div><small>크기</small><b>${sign(d.energy_db)}<em>dB</em></b></div>
      <div><small>속도</small><b>×${Number(d.rate ?? 1).toFixed(2)}</b></div>
    </div>
    <h4>걸린 시간 · 첫 소리까지 ${sec(t.first_audio_ms)}</h4>
    <div class="timings">${steps}</div>
    ${m.speaker_similarity != null ? `<h4>평가</h4><div class="timings"><span>목소리 닮은 정도 <b>${m.speaker_similarity}</b></span><span>들리는 감정 <b>${emoName(m.out_emotion)}</b></span></div>` : ""}`;
}

function done(m) {
  const t = S.turns.get(m.id);
  if (t?.meta) {
    t.meta.timings = { ...(t.meta.timings || {}), ...m.timings };
    const chip = t.el.querySelector(".t-first");
    if (chip) chip.innerHTML = `${icon("timer")}${sec(t.meta.timings.first_audio_ms)}`;
    const more = t.el.querySelector(".more");
    if (more) more.innerHTML = details(t.meta);
  }
  const c = S.cur;
  if (c && c.id === m.id && c.stream) {
    player.after(() => {
      if (c.chunks.length) setUrl(c.id, URL.createObjectURL(encodeWav(concatF32(c.chunks), player.rate())));
    });
  }
  setStatus(S.live ? "listening" : "idle");
}

function error(m) {
  const t = turn(m.id);
  t.el.querySelector(".bot .bubble").outerHTML = `<div class="bubble c-red err"><b>앗, 문제가 생겼어요</b><p>${esc(m.message)}</p></div>`;
  t.el.querySelector(".bot-avatar").outerHTML = `<span class="emo-dot bot-avatar c-red">${icon("face_sad")}</span>`;
  setStatus(S.live ? "listening" : "idle");
  scrollEnd();
}

function remove(id) {
  S.turns.get(id)?.el.remove();
  S.turns.delete(id);
  sync();
}

function setUrl(id, url) {
  const t = S.turns.get(id);
  if (!t) return;
  t.url = url;
  const b = t.el.querySelector(".say-btn");
  if (b) b.disabled = false;
}

function replay(id) {
  const t = S.turns.get(id);
  if (t?.url) player.playUrl(t.url);
  else if (t?.text) speak(t.text);
}

// 데모: 브라우저 기본 영어 음성으로 읽기 (실제 앱에서는 서버가 내 목소리 WAV를 보냄)
function demoSpeak(m) {
  const t = S.turns.get(m.id);
  if (t) {
    t.text = m.text;
    const b = t.el.querySelector(".say-btn");
    if (b) b.disabled = false;
  }
  speak(m.text);
}

function speak(text) {
  const ss = window.speechSynthesis;
  if (!ss) return;
  ss.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "en-US";
  player.htmlPlaying = true;
  u.onend = u.onerror = () => (player.htmlPlaying = false);
  ss.speak(u);
}

function scrollEnd(smooth = true) {
  if (!root?.isConnected) return;
  window.scrollTo({ top: document.documentElement.scrollHeight, behavior: smooth ? "smooth" : "auto" });
}
