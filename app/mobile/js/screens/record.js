// 1차 녹음: 감정별 서버 대본(평온 → 기쁨 → 슬픔 → 화남)을 보여 주고 녹음 → 들어보기 → 제출(서버 저장)
// → 다 하면 목소리 프로필 만들기(서버) → 통역으로. 평온은 꼭 필요하고 나머지 감정은 건너뛸 수 있다.
// 평문 모드(state.plain): 감정 대본 없이 평온 대본 두 개 (script.js recordSteps).
import { state, update, safeName, freeKey } from "../store.js";
import { api } from "../api.js";
import { remember } from "../account.js";
import { startMic, concatF32, encodeWav, levelOf } from "../audio.js";
import { recordSteps, flowPct } from "../script.js";
import { EMO, EMOS, emoName } from "../emo.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { confetti, esc, toast } from "../ui.js";
import { tuneLeft, voiceSheet } from "./voices.js";

const TARGET_S = 15;  // 진행 막대 한 칸이 거의 차는 길이 (권장 10~20초)
const MIN_S = 3;      // 서버가 받는 최소 길이
const SKIP_MS = 300;  // 시작 효과음이 녹음에 섞이지 않도록 처음 0.3초는 버린다
const QUIET = 0.01;   // 가장 큰 소리가 이보다 작으면(최대 음량의 1%) 소리가 안 들어온 것 (마이크 꺼짐·다른 장치)
const BARS = 24;

let cleanup = null;
let hooks = null;     // 화면 확인용 (?rec=rec|ready|ok|bad|building|tuning|done|fail)

export function leave() {
  cleanup?.();
  cleanup = null;
}

export function preview(kind) {
  hooks?.[kind]?.();
}

// 녹음을 쌓을 프로필 이름: 내가 녹음하는 목소리(voice).
// 처음이면 이름으로 만들되, 서버에 같은 이름이 있으면 이름_2 처럼 새 이름을 쓴다 (남의 프로필 보호).
function voiceKey(ctx) {
  if (state.voice) return state.voice;
  const key = freeKey(safeName(state.name), new Set(ctx.profiles.map((p) => p.name)));
  if (ctx.online) { // 서버 목록을 확인했을 때만 확정
    update({ voice: key });
    remember({ voice: key });
  }
  return key;
}

const handled = (v) => v > 0 || v === -1; // 저장했거나(초) 건너뜀(-1)

export function render(view, ctx) {
  const key = voiceKey(ctx);
  const steps = recordSteps(ctx.script, state.plain);   // 평문 모드면 평온 대본 두 개만
  const done = state.recorded[key] || {};
  const idx = steps.findIndex((r) => !handled(done[r.id]));
  if (idx < 0) return renderBuild(view, ctx, key);
  renderStep(view, ctx, key, steps, idx);
}

function mark(key, id, value) {
  update({ recorded: { ...state.recorded, [key]: { ...(state.recorded[key] || {}), [id]: value } } });
}

const backBtn = () => state.profile
  ? `<button class="icon-btn" data-act="back" aria-label="통역으로 돌아가기">${icon("close")}</button>`
  : `<button class="icon-btn" data-act="back" aria-label="이름 다시 쓰기">${icon("back")}</button>`;

// ---------- 녹음 한 단계 ----------
function renderStep(view, ctx, key, steps, idx) {
  leave();
  const step = steps[idx];
  const n = steps.length;
  const base = flowPct(2 + idx, n), span = flowPct(3 + idx, n) - base;
  const color = EMO[step.emotion]?.color || "blue";

  view.innerHTML = `<div class="flow">
    <header class="flow-top">${backBtn()}<div class="progress"><i style="width:${base}%"></i></div></header>
    <div class="banner-slot"></div>
    <main class="flow-body">
      <p class="step-tag">
        <span class="emo-chip c-${color}">${icon("face_" + step.emotion)}${emoName(step.emotion)}</span>
        <span>1차 녹음 · ${idx + 1}/${n}</span>
        ${step.required ? `<span class="need-tag">꼭 필요해요</span>` : ""}
      </p>
      <h1 class="flow-title">${esc(step.title)}</h1>
      <p class="flow-sub">${esc(step.guide)}</p>
      <div class="script-card">${esc(step.text)}</div>
      <div class="recorder">
        <button class="mic blue" data-act="rec" aria-label="녹음 시작">${icon("mic")}</button>
        <div class="rec-time">0.0초</div>
        <div class="wave" hidden>${"<i></i>".repeat(BARS)}</div>
        <p class="rec-hint">버튼을 누르고 읽기 시작하세요</p>
        <div class="rec-tools" hidden>
          <button class="btn sm ghost" data-act="play">${icon("play")}<span>들어보기</span></button>
          <button class="btn sm ghost" data-act="redo">${icon("refresh")}<span>다시 녹음</span></button>
        </div>
      </div>
    </main>
    <footer class="flow-foot"></footer>
  </div>`;

  const root = view.firstElementChild;
  const q = (s) => root.querySelector(s);
  const bar = q(".flow-top .progress i"), mic = q(".mic"), time = q(".rec-time"), wave = q(".wave");
  const hintEl = q(".rec-hint"), tools = q(".rec-tools"), playBtn = q('[data-act="play"]'), foot = q(".flow-foot");
  const bars = [...wave.children];
  const levels = new Array(BARS).fill(0);

  let mode = "idle"; // idle | starting | rec | ready | saving | done
  let stopMic = null, chunks = [], samples = 0, t0 = 0, tClick = 0, timer = 0, raf = 0;
  let seconds = 0, fake = false, level = 0, clipUrl = "", player = null, peak = 0;

  cleanup = () => {
    stopMic?.();
    stopMic = null;
    clearInterval(timer);
    cancelAnimationFrame(raf);
    stopPlay();
    if (clipUrl) URL.revokeObjectURL(clipUrl);
  };

  const tooQuiet = () => !fake && peak < QUIET;
  const hint = (text, warn = false) => { hintEl.textContent = text; hintEl.classList.toggle("warn", warn); };

  function footNormal() {
    foot.className = "flow-foot";
    foot.innerHTML = `<div class="foot-row">
      ${step.required ? "" : `<button class="btn ghost" data-act="skip">건너뛰기</button>`}
      <button class="btn green" data-act="submit">제출하기</button></div>`;
    paint();
  }

  function paint() {
    const live = mode === "rec" || mode === "starting";
    mic.hidden = !(mode === "idle" || live);
    mic.classList.toggle("on", mode === "rec");
    mic.innerHTML = icon(mode === "rec" ? "stop" : "mic");
    mic.setAttribute("aria-label", mode === "rec" ? "녹음 끝내기" : "녹음 시작");
    wave.hidden = mode !== "rec";
    tools.hidden = !(mode === "ready" || mode === "saving");
    const sub = foot.querySelector('[data-act="submit"]');
    if (sub) sub.disabled = !(mode === "ready" && seconds >= MIN_S && !tooQuiet());
  }

  function drawWave() {
    levels.shift();
    levels.push(fake ? 0.2 + Math.random() * 0.6 : Math.min(1, level * 1.4));
    level *= 0.6;
    bars.forEach((b, i) => b.style.setProperty("--h", levels[i].toFixed(2)));
    raf = requestAnimationFrame(drawWave);
  }

  async function start() {
    if (mode !== "idle" && mode !== "ready") return;
    stopPlay();
    chunks = []; samples = 0; seconds = 0; fake = false; level = 0; peak = 0;
    mode = "starting";
    paint();
    hint("마이크 켜는 중…");
    tClick = performance.now();
    sfx("recStart");
    try {
      stopMic = await startMic((f) => {
        if (performance.now() - tClick < SKIP_MS) return;
        chunks.push(f);
        samples += f.length;
        for (let i = 0; i < f.length; i++) { const a = Math.abs(f[i]); if (a > peak) peak = a; }
        level = Math.max(level, levelOf(f));
      }, { raw: true }); // 등록 녹음은 브라우저의 잡음 제거를 끈 원래 목소리로
    } catch (e) {
      if (!state.demo) {
        mode = "idle";
        paint();
        hint("버튼을 누르고 읽기 시작하세요");
        sfx("wrong");
        return toast(e.message, "error");
      }
      fake = true; // 데모: 마이크가 없어도 녹음하는 척
      toast("데모: 마이크 없이 녹음하는 흉내만 내요");
    }
    if (!root.isConnected) { stopMic?.(); stopMic = null; return; } // 켜지는 사이에 화면을 떠남
    mode = "rec";
    t0 = Date.now();
    paint();
    hint("다 읽으면 버튼을 한 번 더 눌러 주세요");
    timer = setInterval(tick, 100);
    tick();
    drawWave();
  }

  function tick() {
    seconds = (Date.now() - t0) / 1000;
    time.textContent = `${seconds.toFixed(1)}초`;
    bar.style.width = base + span * 0.9 * Math.min(1, seconds / TARGET_S) + "%";
  }

  function stop() {
    stopMic?.();
    stopMic = null;
    clearInterval(timer);
    cancelAnimationFrame(raf);
    sfx("recStop"); // 마이크를 끈 뒤에 소리를 낸다
    if (!fake) seconds = samples / 16000; // 실제로 저장되는 길이
    if (clipUrl) URL.revokeObjectURL(clipUrl);
    clipUrl = fake ? "" : URL.createObjectURL(encodeWav(concatF32(chunks)));
    mode = "ready";
    paint();
    time.textContent = `${seconds.toFixed(1)}초`;
    if (tooQuiet()) {
      sfx("wrong");
      return hint("소리가 거의 녹음되지 않았어요. 마이크가 켜져 있는지 확인하고 다시 녹음해 주세요", true);
    }
    const ok = seconds >= MIN_S;
    hint(ok ? "좋아요! 들어 보고 제출해 주세요" : `${MIN_S}초 이상 녹음해 주세요`, !ok);
  }

  function play() {
    if (player) return stopPlay();
    if (!clipUrl) return toast("데모에서는 들어볼 녹음이 없어요");
    player = new Audio(clipUrl);
    player.onended = stopPlay;
    player.play().catch(stopPlay);
    playBtn.innerHTML = `${icon("stop")}<span>멈추기</span>`;
  }

  function stopPlay() {
    player?.pause();
    player = null;
    playBtn.innerHTML = `${icon("play")}<span>들어보기</span>`;
  }

  async function submit() {
    if (mode !== "ready" || seconds < MIN_S || tooQuiet()) return;
    stopPlay();
    mode = "saving";
    paint();
    const sub = foot.querySelector('[data-act="submit"]');
    sub.disabled = true;
    sub.textContent = "저장 중…";
    try {
      const wav = fake ? new Blob([], { type: "audio/wav" }) : encodeWav(concatF32(chunks));
      const r = await api().enrollClip(key, step.emotion, wav, seconds);
      mark(key, step.id, r.seconds || seconds);
      if (root.isConnected) success(r);
    } catch (e) {
      if (root.isConnected) failure(e.message || String(e));
    }
  }

  function success(r) {
    mode = "done";
    paint();
    tools.hidden = true;
    hint("녹음이 저장됐어요");
    bar.style.width = base + span + "%";
    const p = r.prosody || {};
    const facts = [
      `${r.seconds ?? seconds.toFixed(1)}초`,
      p.f0_mean_hz ? `목소리 높이 ${Math.round(p.f0_mean_hz)}Hz` : "",
      p.speech_rate ? `1초에 ${p.speech_rate.toFixed(1)}글자` : "",
    ].filter(Boolean).join(" · ");
    foot.className = "flow-foot result ok";
    foot.innerHTML = `
      <div class="result-head"><span class="result-ico">${icon("check")}</span><div><b>좋아요! 저장됐어요</b><small>${esc(facts)}</small></div></div>
      <button class="btn green block" data-act="continue">계속</button>`;
    sfx("correct");
  }

  function failure(msg) {
    mode = "ready";
    paint();
    foot.className = "flow-foot result bad";
    foot.innerHTML = `
      <div class="result-head"><span class="result-ico">${icon("close")}</span><div><b>앗, 저장하지 못했어요</b><small>${esc(msg)}</small></div></div>
      <button class="btn red block" data-act="retry">다시 하기</button>`;
    sfx("wrong");
  }

  root.addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (!act) return;
    if (act === "back") ctx.go(state.profile ? "live" : "name");
    else if (act === "rec") mode === "rec" ? stop() : start();
    else if (act === "redo") start();
    else if (act === "play") play();
    else if (act === "submit") submit();
    else if (act === "retry") footNormal();
    else if (act === "skip" && (mode === "idle" || mode === "ready")) {
      cleanup?.();
      mark(key, step.id, -1);
      sfx("next");
      render(view, ctx);
    }
    else if (act === "continue") {
      if (idx + 1 < n) sfx("next");
      render(view, ctx); // 다음 단계 (다 했으면 목소리 만들기)
    }
  });

  footNormal();
  ctx.paintBanners();

  hooks = {
    rec() {
      fake = true; mode = "rec"; t0 = Date.now() - 8400; paint(); tick();
      hint("다 읽으면 버튼을 한 번 더 눌러 주세요");
      bars.forEach((b, i) => b.style.setProperty("--h", (0.2 + 0.7 * Math.abs(Math.sin(i * 0.7))).toFixed(2)));
    },
    ready() { fake = true; peak = 1; seconds = 12.4; mode = "ready"; paint(); time.textContent = "12.4초"; hint("좋아요! 들어 보고 제출해 주세요"); },
    ok() { fake = true; seconds = 12.4; time.textContent = "12.4초"; success({ seconds: 12.4, prosody: { f0_mean_hz: 182, speech_rate: 5.6 } }); },
    bad() { fake = true; seconds = 12.4; mode = "ready"; failure("서버에 연결할 수 없어요"); },
    building: () => renderBuild(view, ctx, key, "building"),
    done: () => renderBuild(view, ctx, key, "done"),
    tuning: () => renderBuild(view, ctx, key, "tuning"),
    fail: () => renderBuild(view, ctx, key, "fail"),
  };
}

// ---------- 목소리 프로필 만들기 ----------
function renderBuild(view, ctx, key, pv) {
  leave();
  view.innerHTML = `<div class="flow">
    <header class="flow-top"><span class="icon-btn-gap"></span><div class="progress"><i style="width:100%"></i></div></header>
    <div class="banner-slot"></div>
    <main class="flow-body center">
      <div class="big-badge c-blue pulse">${icon("wave")}</div>
      <h1 class="flow-title">내 목소리를 만들고 있어요</h1>
      <p class="flow-sub">녹음에서 목소리 특징을 뽑는 중이에요. 잠시만 기다려 주세요.</p>
      <div class="progress indet"><i></i></div>
      <div class="emo-row"></div>
    </main>
    <footer class="flow-foot" hidden></footer>
  </div>`;
  const root = view.firstElementChild;
  const q = (s) => root.querySelector(s);
  const badge = q(".big-badge"), title = q(".flow-title"), sub = q(".flow-sub"), foot = q(".flow-foot");

  function built(emotions = []) {
    badge.className = "big-badge c-green pop";
    badge.innerHTML = icon("check");
    title.textContent = "준비 완료!";
    sub.innerHTML = "이제 한국어로 말하면 <b>내 목소리</b>로 영어·중국어·일본어 등이 나와요.";
    q(".emo-row").innerHTML = EMOS.filter((e) => emotions.includes(e)).map((e) =>
      `<span class="emo-chip c-${EMO[e].color}">${icon("face_" + e)}${emoName(e)}</span>`).join("");
    sub.classList.remove("err");
    q(".progress.indet").hidden = true;
    foot.hidden = false;
    foot.innerHTML = `<button class="btn green block" data-act="go">통역 시작하기</button>`;
    confetti();
    sfx("complete");
  }

  function failed(msg) {
    badge.className = "big-badge c-red pop";
    badge.innerHTML = icon("close");
    title.textContent = "목소리를 만들지 못했어요";
    // 동시통역 전용 서버(RunPod live_server.sh)에는 목소리 만들기(XTTS)가 없다
    sub.textContent = /TTS/.test(msg) ? "이 서버는 동시통역 전용이라 새 목소리를 만들 수 없어요. 이미 있는 목소리로 시작해 보세요." : msg;
    sub.classList.add("err");
    q(".progress.indet").hidden = true;
    foot.hidden = false;
    foot.innerHTML = `
      <button class="btn red block" data-act="again">다시 시도</button>
      <button class="btn blue block" data-act="pick">이미 있는 목소리로 시작</button>
      <button class="btn ghost block" data-act="rerecord">처음부터 다시 녹음</button>`;
    sfx("wrong");
  }

  // 목소리 맞추기(서버, 약 4분)가 끝나야 '준비 완료'. 그 전에 쓰면 남 목소리 수준이라 (12-06 사용자 요청)
  async function waitTune(emotions) {
    const bar = q(".flow-body .progress");
    let shown = false;
    while (root.isConnected) {
      let t;
      try { t = await api().voiceReady(key); } catch { t = { ready: true }; }   // 이 기능이 없는 예전 서버는 바로 준비
      if (!root.isConnected) return;
      if (t.status === "failed") return failed(t.message || "목소리를 맞추지 못했어요. 다시 녹음해 주세요");
      if (t.ready) {
        bar.classList.add("indet");
        bar.firstElementChild.style.width = "";
        return built(emotions);
      }
      if (!shown) {
        shown = true;
        badge.className = "big-badge c-blue pulse";
        badge.innerHTML = icon("wave");
        title.textContent = "목소리를 맞추는 중이에요";
        bar.classList.remove("indet");
        foot.hidden = false;
        foot.innerHTML = `<button class="btn ghost block" data-act="browse">기다리는 동안 둘러보기</button>`;
      }
      const pct = Math.min(95, Math.round((100 * t.elapsed_s) / (t.expected_s || 240)));
      bar.firstElementChild.style.width = `${Math.max(4, pct)}%`;
      sub.innerHTML = `내 목소리와 더 닮게 맞추고 있어요.<br><b>${tuneLeft(t)}</b> · 다 맞추면 바로 통역할 수 있어요.`;
      await new Promise((r) => setTimeout(r, 3000));
    }
  }

  async function run() {
    badge.className = "big-badge c-blue pulse";
    badge.innerHTML = icon("wave");
    title.textContent = "내 목소리를 만들고 있어요";
    sub.textContent = "녹음에서 목소리 특징을 뽑는 중이에요. 잠시만 기다려 주세요.";
    sub.classList.remove("err");
    q(".progress.indet").hidden = false;
    foot.hidden = true;
    try {
      const r = await api().build(key);
      const done = state.recorded[key] || {};
      update({ profile: key, voice: key });
      remember({ profile: key, voice: key });
      if (root.isConnected) await waitTune(r?.emotions || EMOS.filter((e) => done[e] > 0));
    } catch (e) {
      if (root.isConnected) failed(e.message || String(e));
    }
  }

  root.addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "go" || act === "browse") ctx.go("live");
    else if (act === "again") run();
    else if (act === "pick") voiceSheet(ctx);
    else if (act === "rerecord") {
      const rec = { ...state.recorded };
      delete rec[key];
      update({ recorded: rec });
      render(view, ctx);
    }
  });

  ctx.paintBanners();
  if (pv === "done") return built(["neutral", "happy", "sad", "angry"]);
  if (pv === "fail") return failed("평온한(neutral) 등록 음성은 꼭 필요합니다 (감정 판단의 기준선)");
  if (pv === "building") return;
  if (pv === "tuning") return waitTune(["neutral", "happy", "sad", "angry"]);
  run();
}
