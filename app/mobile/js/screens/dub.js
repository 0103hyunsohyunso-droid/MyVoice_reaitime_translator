// 영상 더빙 화면 (12-08): 영상 올리기 → 서버(app/dub_jobs.py)가 줄 세워 하나씩 더빙 → 진행 보기 → 결과 보기·내려받기.
// 서버가 하는 일 (pipeline/dub.py): 목소리/배경음 나누기 → 받아쓰기 + 누가 말했는지 나누기 → 사람마다 목소리 맞추기
//   → 번역 → 너무 긴 번역 줄이기 → 사람마다 자기 목소리로 바꿔 배경음과 섞기 → 영상에 다시 붙이기.
// 녹음은 필요 없다. 결과는 서버(Pod)의 컨테이너 디스크에만 있어서 Pod 을 끄면 사라진다 → 내려받기를 안내.
import { state, update } from "../store.js";
import { api } from "../api.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { esc, sheet, toast } from "../ui.js";

const LANGS = { en: "영어", zh: "중국어", ja: "일본어", es: "스페인어", fr: "프랑스어", de: "독일어" };
const STAGES = [
  ["separate", "목소리와 배경음 나누기"],
  ["asr", "받아쓰기 · 누가 말했는지 나누기"],
  ["voices", "사람마다 목소리 맞추기"],
  ["translate", "번역하기"],
  ["tighten", "너무 긴 번역 줄이기"],
  ["mix", "사람마다 자기 목소리로 말하게 하기"],
  ["finish", "영상에 다시 붙이기"],
];
const STAGE_NAME = Object.fromEntries(STAGES);
const SPK = ["c-blue", "c-green", "c-purple", "c-yellow", "c-red", "c-gray"];
const ACCEPT = ".mp4,.mov,.m4v,.mkv,.webm,.avi,video/*";
const EXT = /\.(mp4|mov|m4v|mkv|webm|avi)$/i;
const POLL_MS = 3000;

let V = null;    // 지금 그려진 더빙 화면
let UP = null;   // 올리는 중인 영상 (화면을 떠났다 와도 이어서 보이게 화면 밖에 둔다)

// ---------- 숫자 → 말 ----------
function dur(s) {
  s = Math.max(0, Math.round(s || 0));
  if (s < 60) return `${s}초`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return r ? `${m}분 ${r}초` : `${m}분`;
  return `${Math.floor(m / 60)}시간 ${m % 60}분`;
}
function eta(s) {
  if (s == null) return "";
  if (s < 75) return "1분 안에 끝나요";
  const m = Math.round(s / 60);
  return m < 60 ? `약 ${m}분 남음` : `약 ${Math.floor(m / 60)}시간 ${m % 60}분 남음`;
}
const mb = (b) => (b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(1)} GB` : `${Math.max(0.1, b / 1024 ** 2).toFixed(b < 10 * 1024 ** 2 ? 1 : 0)} MB`);
const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

// ---------- 화면 ----------
export function render(view, ctx) {
  V = { ctx, view, jobs: [], info: null, open: null, job: null, file: null, seconds: 0, timer: 0, alive: true, audio: null };
  view.innerHTML = `<div class="dubs">
    <header class="appbar">
      <button class="icon-btn" data-act="home" aria-label="기능 고르기" title="기능 고르기">${icon("home")}</button>
      <span class="appbar-title">영상 더빙</span>
      <span class="spacer"></span>
      <span class="demo-pill demo-only">데모</span>
      <button class="icon-btn" data-act="settings" aria-label="설정">${icon("gear")}</button>
    </header>
    <div class="banner-slot"></div>
    <div class="page dub-page"></div>
  </div>`;
  const root = view.firstElementChild;      // #view 는 화면들이 같이 쓰는 그릇 → 듣기는 이 화면 뿌리에
  root.addEventListener("click", onClick);
  root.addEventListener("change", onChange);
  window.addEventListener("popstate", onPop);
  window.addEventListener("beforeunload", onUnload);
  const back = history.state?.dub;   // 설정에 갔다가 '뒤로' 온 경우: 보던 더빙을 다시 연다
  if (back) openJob(back, false);
  else paintList();
  load();
}

export function leave() {
  if (!V) return;
  V.alive = false;
  clearTimeout(V.timer);
  V.audio?.pause();
  window.removeEventListener("popstate", onPop);
  window.removeEventListener("beforeunload", onUnload);
  V = null;
}

const page = () => V?.view.querySelector(".dub-page");
const bar = () => V?.view.querySelector(".appbar");

function setBar(detail) {
  const first = bar().querySelector(".icon-btn");
  first.dataset.act = detail ? "back" : "home";
  first.setAttribute("aria-label", detail ? "목록으로" : "기능 고르기");
  first.title = detail ? "목록으로" : "기능 고르기";
  first.innerHTML = icon(detail ? "back" : "home");
}

// 서버에서 목록 받기 → 다시 그리기 → 만드는 중이면 몇 초 뒤 또 보기
async function load() {
  if (!V?.alive) return;
  clearTimeout(V.timer);
  const me = V;
  try {
    if (V.open) {
      const prev = V.job?.status;
      const j = await api().dub.get(V.open);
      if (!me.alive || me.open !== j.id) return;
      const changed = prev !== j.status;
      V.job = j;
      if (changed) {
        paintDetail();
        if (prev && j.status === "done") { sfx("complete"); toast("더빙이 다 됐어요!", "ok"); }
      } else paintRun();
    } else {
      const r = await api().dub.list();
      if (!me.alive || me.open) return;
      const before = new Map(V.jobs.map((j) => [j.id, j.status]));
      V.jobs = r.jobs || [];
      V.info = r;
      if (V.jobs.some((j) => before.get(j.id) && before.get(j.id) !== "done" && j.status === "done")) sfx("complete");
      paintJobs();
    }
  } catch (e) {
    if (!me.alive) return;
    if (e.status === 404 && V.open) { toast("없는 더빙이에요 (서버가 새로 켜졌을 수 있어요)", "error"); return closeJob(); }
    if (e.status === 401) { toast("로그인이 만료됐어요. 다시 로그인해 주세요", "error"); return; }
    const box = V.view.querySelector(".job-list");
    if (box && !V.jobs.length) box.innerHTML = `<p class="hint">더빙 목록을 불러오지 못했어요: ${esc(e.message)}</p>`;
  }
  const busy = V.open ? ["queued", "running"].includes(V.job?.status)
    : V.jobs.some((j) => j.status === "queued" || j.status === "running");
  if (busy || UP) V.timer = setTimeout(tick, POLL_MS);
}

// 탭이 안 보일 때는 서버에 묻지 않고 기다리기
function tick() {
  if (!V?.alive) return;
  if (document.hidden) V.timer = setTimeout(tick, POLL_MS);
  else load();
}

// ---------- 목록 + 새 영상 ----------
function paintList() {
  setBar(false);
  const lang = LANGS[state.dubLang] ? state.dubLang : "en";
  page().innerHTML = `
    <section class="card dub-new">
      <h2 class="card-h">새 영상 더빙하기</h2>
      <label class="drop">
        <input type="file" accept="${ACCEPT}" data-k="file">
        <span class="drop-ico">${icon("film")}</span>
        <span class="drop-text"><b class="drop-name">영상 고르기</b><small class="drop-meta">mp4 · mov · mkv · webm</small></span>
      </label>
      <div class="field">
        <span>어떤 말로 바꿀까요?</span>
        <div class="seg lang-seg" role="radiogroup" aria-label="더빙 언어">
          ${Object.entries(LANGS).map(([k, n]) => `<button class="seg-btn${k === lang ? " on" : ""}" role="radio" aria-checked="${k === lang}" data-lang="${k}">${n}</button>`).join("")}
        </div>
      </div>
      <label class="consent">
        <input type="checkbox" data-k="consent">
        <span><b>영상 속 사람들의 목소리를 써도 되는 영상이에요</b>
          <small>내가 찍었거나 나오는 사람에게 허락받은 영상만 올려 주세요. 결과는 내 계정에서만 보여요.</small></span>
      </label>
      <p class="hint est" hidden></p>
      <button class="btn blue block" data-act="start" disabled>${icon("upload")}<span>올리고 더빙 시작</span></button>
      <div class="up-box" hidden>
        <div class="up-row"><b class="up-label">올리는 중…</b><span class="up-pct muted"></span></div>
        <div class="progress"><i style="width:0%"></i></div>
        <div class="up-row"><small class="up-sub muted">이 화면을 닫지 마세요. 다 올리면 닫아도 서버에서 계속 만들어요.</small>
          <button class="btn sm ghost" data-act="cancel">멈추기</button></div>
      </div>
    </section>
    <section class="group">
      <h2>내 더빙</h2>
      <div class="job-list"><div class="progress indet"><i></i></div></div>
    </section>
    <p class="hint">결과는 서버에 잠시만 저장돼요. 서버(Pod)를 끄면 사라지니, 다 되면 ${icon("download")} 내려받아 두세요.</p>`;
  paintPick();
  paintUpload();
  if (V.info) paintJobs();
}

function paintJobs() {
  const box = V?.view.querySelector(".job-list");
  if (!box) return;
  if (!V.jobs.length) {
    box.innerHTML = `<p class="empty muted">아직 더빙한 영상이 없어요. 위에서 영상을 골라 보세요.</p>`;
    return;
  }
  box.innerHTML = V.jobs.map((j) => {
    const st = jobStatus(j);
    return `<button class="job" data-id="${esc(j.id)}">
      <span class="job-ico ${st.color}">${icon(st.icon)}</span>
      <span class="job-text">
        <b>${esc(j.name || "영상")}</b>
        <small>${LANGS[j.lang] || j.lang}${j.seconds ? ` · ${dur(j.seconds)}` : ""} · <span class="${st.err ? "err" : ""}">${esc(st.text)}</span></small>
        ${st.bar != null ? `<span class="progress${st.bar < 0 ? " indet" : ""}"><i style="width:${Math.max(0, st.bar)}%"></i></span>` : ""}
      </span>
      ${icon("chevRight")}
    </button>`;
  }).join("");
}

function jobStatus(j) {
  if (j.status === "done") return { icon: "check", color: "c-green", text: "다 됐어요 · 눌러서 보기" };
  if (j.status === "error") return { icon: "close", color: "c-red", text: j.message || "만들지 못했어요", err: true };
  if (j.status === "uploading") {
    const mine = UP && UP.id === j.id;
    return mine ? { icon: "upload", color: "c-blue", text: `올리는 중 ${Math.round(UP.pct * 100)}%`, bar: UP.pct * 100 }
      : { icon: "close", color: "c-gray", text: "올리다 멈췄어요 · 지우고 다시 올려 주세요", err: true };
  }
  if (j.status === "queued") return { icon: "timer", color: "c-gray", text: `차례 기다리는 중 (${j.queue || 1}번째)`, bar: -1 };
  return { icon: "film", color: "c-purple", text: `${STAGE_NAME[j.stage] || "만드는 중"} · ${Math.round(j.pct)}%${j.eta_s != null ? ` · ${eta(j.eta_s)}` : ""}`, bar: j.pct };
}

// 고른 영상: 이름·크기·길이 → 걸릴 시간 안내, 시작 단추 켜기
function paintPick() {
  const q = (s) => V.view.querySelector(s);
  if (!q(".drop")) return;
  const f = V.file, busy = !!UP;
  q(".drop").classList.toggle("has", !!f);
  q(".drop-name").textContent = f ? f.name : "영상 고르기";
  q(".drop-meta").textContent = f ? `${mb(f.size)}${V.seconds ? ` · ${dur(V.seconds)}` : ""} · 눌러서 바꾸기` : "mp4 · mov · mkv · webm";
  const est = q(".est");
  const speed = V.info?.speed || 4.5;
  const waiting = V.jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  est.hidden = !f;
  est.innerHTML = !f ? "" : V.seconds
    ? `만드는 데 <b>약 ${dur(Math.max(60, Math.round(V.seconds * speed / 60) * 60))}</b> 걸려요 (영상 길이의 ${speed}배쯤)${waiting ? `. 앞에 ${waiting}개가 있어서 그만큼 더 기다려요` : ""}.`
    : `만드는 데 영상 길이의 ${speed}배쯤 걸려요.`;
  q('[data-act="start"]').disabled = !f || !q('[data-k="consent"]').checked || busy;
  q('[data-k="file"]').disabled = busy;
}

function paintUpload() {
  const box = V?.view.querySelector(".up-box");
  if (!box) return;
  box.hidden = !UP;
  if (!UP) return;
  const sent = UP.pct * UP.size, el = (Date.now() - UP.t0) / 1000;
  const left = UP.pct > 0.02 && el > 2 ? (el * (1 - UP.pct)) / UP.pct : null;
  box.querySelector(".up-label").textContent = `올리는 중 ${Math.round(UP.pct * 100)}%`;
  box.querySelector(".up-pct").textContent = `${mb(sent)} / ${mb(UP.size)}${left != null ? ` · ${eta(left)}` : ""}`;
  box.querySelector(".progress > i").style.width = `${UP.pct * 100}%`;
}

function pickFile(f) {
  if (!f) return;
  const max = (V.info?.max_mb || 2048) * 1024 * 1024;
  if (!EXT.test(f.name)) return toast("mp4 · mov · mkv · webm 영상만 올릴 수 있어요", "error");
  if (f.size > max) return toast(`영상은 ${mb(max)}까지 올릴 수 있어요`, "error");
  V.file = f;
  V.seconds = 0;
  paintPick();
  // 영상 길이 미리 읽기 (브라우저가 못 읽는 형식이면 건너뜀 → 서버가 잼)
  const v = document.createElement("video");
  const url = URL.createObjectURL(f);
  v.preload = "metadata";
  v.muted = true;
  const done = () => URL.revokeObjectURL(url);
  v.onloadedmetadata = () => {
    if (V?.file === f && isFinite(v.duration)) { V.seconds = v.duration; paintPick(); }
    done();
  };
  v.onerror = done;
  v.src = url;
}

async function startUpload() {
  const file = V.file, lang = state.dubLang;
  if (!file || UP) return;
  const ctrl = new AbortController();
  UP = { name: file.name, size: file.size, pct: 0, id: "", ctrl, t0: Date.now() };
  sfx("next");
  paintPick();
  paintUpload();
  try {
    const j = await api().dub.upload(file, lang, {
      signal: ctrl.signal, chunkMb: V?.info?.chunk_mb || 8, seconds: V?.seconds || 0,
      onProgress: (p, id) => { if (UP) { UP.pct = p; UP.id = id; } paintUpload(); },
    });
    UP = null;
    toast("다 올렸어요. 서버에서 더빙을 시작해요", "ok");
    if (!V?.alive) return;
    V.file = null;
    V.seconds = 0;
    openJob(j.id);
  } catch (e) {
    const id = e.id || UP?.id;
    UP = null;
    if (e.aborted) {
      if (id) api().dub.remove(id).catch(() => {});   // 반쯤 올린 영상은 서버에서 지움
      toast("올리기를 멈췄어요");
    } else {
      sfx("wrong");
      toast(e.message || "올리지 못했어요", "error");
    }
    if (V?.alive && !V.open) { paintPick(); paintUpload(); load(); }
  }
}

// ---------- 더빙 하나 자세히 ----------
function openJob(id, push = true) {
  V.open = id;
  V.job = null;
  if (push) history.pushState({ dub: id }, "", "#dub");
  setBar(true);
  page().innerHTML = `<div class="progress indet"><i></i></div>`;
  window.scrollTo(0, 0);
  load();
}

function closeJob() {
  if (!V) return;
  V.audio?.pause();
  V.open = null;
  V.job = null;
  if (history.state?.dub) history.replaceState(null, "", "#dub");
  paintList();
  load();
}

function onPop() {
  if (V?.open && history.state?.dub !== V.open) closeJob();
}

function onUnload(e) {
  if (UP) { e.preventDefault(); e.returnValue = ""; }   // 올리는 중에 창을 닫으려 하면 한 번 묻기
}

function paintDetail() {
  const j = V.job, R = j.result || {};
  const spk = R.speakers || [];
  const idx = new Map(spk.map((s, i) => [s.id, i]));
  const head = `<div class="dd-head">
    <h1>${esc(j.name || "영상")}</h1>
    <div class="chips">
      <span class="chip">한국어 → ${LANGS[j.lang] || j.lang}</span>
      ${j.seconds ? `<span class="chip">${dur(j.seconds)}</span>` : ""}
      ${spk.length ? `<span class="chip">나온 사람 ${spk.length}명</span>` : ""}
    </div>
  </div>`;
  const del = `<button class="btn ghost block danger" data-act="delete">${icon("trash")}<span>이 더빙 지우기</span></button>`;

  if (j.status === "queued" || j.status === "running") {
    page().innerHTML = `${head}
      <section class="card run-card">
        <div class="run-top"><b class="run-pct"></b><span class="run-eta muted"></span></div>
        <div class="progress"><i></i></div>
        <ol class="stages">${STAGES.map(([k, n]) => `<li data-s="${k}"><span class="st-dot"></span><span>${n}</span></li>`).join("")}</ol>
        <p class="hint">이 화면을 닫거나 휴대폰을 꺼도 서버에서 계속 만들어요. 다 되면 '내 더빙'에 나와요.</p>
      </section>${del}`;
    return paintRun();
  }
  if (j.status !== "done") {
    page().innerHTML = `${head}
      <section class="card err-card">
        <b>${j.status === "uploading" ? "영상을 다 올리지 못했어요" : "더빙을 만들지 못했어요"}</b>
        <p class="muted">${esc(j.message || "지우고 다시 올려 주세요.")}</p>
      </section>${del}`;
    return;
  }

  const F = (p, dl) => api().dub.fileUrl(j.id, p, dl);
  const subs = (R.subs || []).map((s) => {
    const code = s.slice(5, 7);
    const label = code === "ko" ? "한국어 (원래 말)" : LANGS[code] || code;
    return `<track kind="subtitles" srclang="${code}" label="${label}" src="${F(s)}"${code === j.lang ? " default" : ""}>`;
  }).join("");
  const lines = R.lines || [];
  page().innerHTML = `${head}
    <div class="player"><video controls playsinline preload="metadata" src="${F("dubbed.mp4")}">${subs}</video></div>
    <div class="row player-row">
      <div class="seg vsrc" role="radiogroup" aria-label="들을 소리">
        <button class="seg-btn on" data-src="dub" role="radio" aria-checked="true">더빙 (${LANGS[j.lang] || j.lang})</button>
        <button class="seg-btn" data-src="orig" role="radio" aria-checked="false">원본 (한국어)</button>
      </div>
      ${state.demo ? "" : `<a class="btn green" href="${F("dubbed.mp4", 1)}" download>${icon("download")}<span>영상 내려받기</span></a>`}
    </div>
    ${R.note ? `<p class="hint">${esc(R.note)}</p>` : ""}
    ${spk.length ? `<section class="group">
      <h2>나온 사람 ${spk.length}명 · 목소리 들어 보기</h2>
      ${spk.map((s, i) => `<div class="card spk-row">
        <span class="spk-dot ${SPK[i % SPK.length]}">${i + 1}</span>
        <span class="spk-text"><b>사람 ${i + 1}</b>
          <small>말한 시간 ${dur(s.talk_s)} · ${s.tuned ? "목소리 맞춤 함" : "대사가 적어서 기본 흉내만"}</small></span>
        ${s.files?.ref ? `<button class="btn sm ghost" data-play="${s.files.ref}">${icon("play")}<span>원래</span></button>` : ""}
        ${s.files?.dub ? `<button class="btn sm ghost" data-play="${s.files.dub}">${icon("play")}<span>더빙</span></button>` : ""}
      </div>`).join("")}
    </section>` : ""}
    ${lines.length ? `<section class="group">
      <h2>대사 ${lines.length}줄 · 누르면 그 장면으로</h2>
      <div class="lines">${lines.map((L, n) => {
        const i = idx.get(L.spk) ?? 0;
        return `<button class="line" data-n="${n}" data-t="${L.start}">
          <span class="l-time">${clock(L.start)}</span>
          <span class="spk-dot sm ${SPK[i % SPK.length]}" title="사람 ${i + 1}">${i + 1}</span>
          <span class="l-text"><span class="l-ko">${esc(L.text)}</span><span class="l-tr">${esc(L.tr || "")}</span></span>
        </button>`;
      }).join("")}</div>
    </section>` : ""}
    ${del}`;

  const video = page().querySelector("video");
  let cur = -1;
  video.addEventListener("timeupdate", () => {     // 지금 나오는 대사 칠하기
    const t = video.currentTime;
    const n = lines.findIndex((L) => t >= L.start - 0.1 && t <= Math.max(L.end, (L.dub_at || L.start) + (L.dub_s || 0)) + 0.2);
    if (n === cur) return;
    page().querySelector(`.line[data-n="${cur}"]`)?.classList.remove("on");
    cur = n;
    page().querySelector(`.line[data-n="${n}"]`)?.classList.add("on");
  });
}

// 만드는 중 화면의 퍼센트·단계만 바꾸기 (몇 초마다)
function paintRun() {
  const j = V.job, card = page()?.querySelector(".run-card");
  if (!card) return paintDetail();
  const queued = j.status === "queued";
  card.querySelector(".run-pct").textContent = queued ? `차례 기다리는 중 (${j.queue || 1}번째)` : `${Math.round(j.pct)}%`;
  card.querySelector(".run-eta").textContent = queued ? `앞의 더빙이 끝나면 시작해요` : eta(j.eta_s);
  card.querySelector(".progress").classList.toggle("indet", queued);
  card.querySelector(".progress > i").style.width = queued ? "" : `${j.pct}%`;
  const at = STAGES.findIndex(([k]) => k === j.stage);
  card.querySelectorAll(".stages li").forEach((li, i) => {
    li.className = queued ? "" : i < at ? "done" : i === at ? "now" : "";
    li.querySelector(".st-dot").innerHTML = !queued && i < at ? icon("check") : "";
    const extra = i === at && j.total > 1 ? ` (${j.done}/${j.total})` : "";
    li.lastElementChild.textContent = STAGES[i][1] + extra;
  });
}

function playClip(btn) {
  const url = api().dub.fileUrl(V.open, btn.dataset.play);
  if (!url) return toast("데모 모드에서는 목소리를 들을 수 없어요");
  const same = V.audio && V.audio.dataset.src === url && !V.audio.paused;
  V.audio?.pause();
  page().querySelectorAll("[data-play].on").forEach((b) => b.classList.remove("on"));
  if (same) return;
  page().querySelector("video")?.pause();
  V.audio = new Audio(url);
  V.audio.dataset.src = url;
  btn.classList.add("on");
  V.audio.onended = () => btn.classList.remove("on");
  V.audio.play().catch(() => { btn.classList.remove("on"); toast("소리를 재생하지 못했어요", "error"); });
}

function switchSrc(btn) {
  const video = page().querySelector("video");
  if (!video || btn.classList.contains("on")) return;
  const t = video.currentTime, playing = !video.paused;
  page().querySelectorAll(".vsrc .seg-btn").forEach((b) => {
    b.classList.toggle("on", b === btn);
    b.setAttribute("aria-checked", b === btn);
  });
  video.src = api().dub.fileUrl(V.open, btn.dataset.src === "orig" ? "orig" : "dubbed.mp4");
  video.addEventListener("loadedmetadata", () => {
    video.currentTime = t;
    if (playing) video.play().catch(() => {});
  }, { once: true });
}

function askDelete() {
  const running = V.job?.status === "running" || V.job?.status === "queued";
  const s = sheet(`<h3 class="sheet-title">이 더빙을 지울까요?</h3>
    <p class="sheet-sub">${running ? "지금 만드는 중이에요. 멈추고 " : ""}올린 영상과 만든 결과가 서버에서 모두 지워져요. 되돌릴 수 없어요.</p>
    <button class="btn red block" data-act="yes">${icon("trash")}<span>지우기</span></button>
    <button class="btn ghost block" data-act="no">그대로 두기</button>`);
  s.el.addEventListener("click", async (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "no") return s.close();
    if (act !== "yes") return;
    s.close();
    const id = V?.open;
    try {
      await api().dub.remove(id);
      toast("지웠어요");
      if (V?.open === id) history.state?.dub ? history.back() : closeJob();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

// ---------- 누르기 ----------
function onClick(e) {
  const b = e.target.closest("[data-act],[data-id],[data-lang],[data-play],[data-src],.line");
  if (!b || !V) return;
  const act = b.dataset.act;
  if (act === "home") {
    if (UP) return toast("영상을 다 올린 뒤에 바꿀 수 있어요");
    V.ctx.go("home");
  } else if (act === "settings") V.ctx.go("settings");
  else if (act === "back") history.state?.dub ? history.back() : closeJob();
  else if (act === "start") startUpload();
  else if (act === "cancel") UP?.ctrl.abort();
  else if (act === "delete") askDelete();
  else if (b.dataset.id) openJob(b.dataset.id);
  else if (b.dataset.lang) {
    update({ dubLang: b.dataset.lang });
    V.view.querySelectorAll(".lang-seg .seg-btn").forEach((x) => {
      x.classList.toggle("on", x === b);
      x.setAttribute("aria-checked", x === b);
    });
  } else if (b.dataset.play) playClip(b);
  else if (b.dataset.src) switchSrc(b);
  else if (b.classList.contains("line")) {
    const video = page().querySelector("video");
    if (!video) return;
    V.audio?.pause();
    video.currentTime = Math.max(0, +b.dataset.t - 0.3);
    video.play().catch(() => {});
    video.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function onChange(e) {
  const k = e.target.dataset.k;
  if (k === "file") pickFile(e.target.files?.[0]);
  else if (k === "consent") paintPick();
}
