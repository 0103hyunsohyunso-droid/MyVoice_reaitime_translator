// MyVoice 앱 시작점: 화면 순서와 화면 전환
//   로그인 → 기능 고르기(home) → 실시간 통역: 이름 → 1차 녹음 → 번역기
//                              → 영상 더빙: 바로 더빙 화면 (녹음 필요 없음)
import { state, update, subscribe, reset, logout } from "./store.js";
import { api } from "./api.js";
import { checkAccount } from "./account.js";
import { FALLBACK_SCRIPT } from "./script.js";
import { icon } from "./icons.js";
import { esc, toast } from "./ui.js";
import * as Login from "./screens/login.js";
import * as Name from "./screens/name.js";
import * as Record from "./screens/record.js";
import * as Live from "./screens/live.js";
import * as Settings from "./screens/settings.js";
import * as Home from "./screens/home.js";
import * as Dub from "./screens/dub.js";

const SCREENS = { login: Login, home: Home, name: Name, record: Record, live: Live, dub: Dub, settings: Settings };
let current = null;

const ctx = {
  online: null,            // 서버 연결 여부 (null = 아직 확인 전)
  error: "",
  script: FALLBACK_SCRIPT, // 녹음 대본 (서버에 연결되면 서버 것으로)
  profiles: [],            // 서버에 있는 목소리 프로필 [{name, emotions}]
  current: () => current,
  go,
  refresh,
  paintBanners,
  async setDemo(on) {
    Live.stopLive();
    update({ demo: on });
    if (state.account && !!state.account.demo !== on) { // 데모 계정 ↔ 진짜 계정은 섞지 않는다
      logout();
      toast(on ? "데모 모드로 바꿨어요. 아무 이메일로 들어가 보세요" : "진짜 서버 계정으로 다시 로그인해 주세요");
    }
    await refresh();
    if (resolve(current) !== current) go();
  },
};

// 갈 수 있는 화면인지 보고, 아직 안 되면 지금 해야 할 단계로 보낸다
function resolve(want) {
  if (!state.account) return want === "settings" ? "settings" : "login"; // 설정(서버 주소)은 로그인 전에도
  const ok = { home: true, dub: true, name: true, settings: true, record: !!state.name, live: !!state.profile };
  if (ok[want]) return want;
  if (!state.feature) return "home";                 // 로그인 뒤 처음: 실시간 통역 / 영상 더빙 고르기
  if (state.feature === "dub") return "dub";
  return !state.name ? "name" : !state.profile ? "record" : "live";
}

// go(): 다음 단계로 (이름 없이 부르면 지금 해야 할 단계)
// 단계 이동은 방문 기록을 남기지 않는다 → 휴대폰 '뒤로'를 눌러도 번역기에서 녹음 화면으로 돌아가지 않음.
// 설정만 기록을 남겨서 '뒤로'로 번역기에 돌아올 수 있게 한다.
function go(name) {
  const to = resolve(name);
  if (location.hash.slice(1) === to) show(to);
  else if (to === "settings") { history.pushState({ fromApp: true }, "", "#settings"); show(to); }
  else location.replace("#" + to);
}

function show(want) {
  const name = resolve(want);
  if (location.hash.slice(1) !== name) history.replaceState(null, "", "#" + name);
  if (current) SCREENS[current].leave?.();
  current = name;
  document.body.dataset.screen = name;
  const view = document.getElementById("view");
  view.replaceChildren();
  window.scrollTo(0, 0);
  SCREENS[name].render(view, ctx);
  paintBanners();
}

const RENAMED = { "이현서_ft": "이현서" };   // 서버 pipeline/profile.py RENAMED 와 같게

// 서버 상태 새로 보기: 프로필 목록 + 녹음 대본
async function refresh() {
  try {
    const a = api();
    const [list, script] = await Promise.all([a.profiles(), a.script().catch(() => null)]);
    ctx.profiles = Array.isArray(list) ? list : [];
    if (script?.neutral?.text) ctx.script = script;
    ctx.online = true;
    ctx.error = "";
    // 이름이 바뀐 목소리는 새 이름으로 (12-09 이현서_ft → 이현서)
    const has = (n) => ctx.profiles.some((p) => p.name === n);
    if (!state.demo && state.profile && !has(state.profile) && has(RENAMED[state.profile])) {
      update({ profile: RENAMED[state.profile] });
    }
    // 서버에 지금 쓰는 목소리가 없으면(서버를 새로 만든 경우 등) 다시 고르거나 녹음하게 한다
    if (!state.demo && state.profile && !has(state.profile)) {
      update({ profile: "" });
      if (current === "live") {
        toast("서버에 이 목소리가 없어서 다시 녹음해야 해요", "error");
        go("record");
      }
    }
  } catch (e) {
    ctx.online = false;
    ctx.error = e.message || String(e);
  }
  paintBanners();
}

// 서버 연결이 안 될 때 화면 위에 띄우는 안내
function paintBanners() {
  const off = ctx.online === false && !state.demo;
  document.querySelectorAll(".banner-slot").forEach((slot) => {
    slot.innerHTML = off ? `<div class="banner" role="status">
      <span class="banner-ico">${icon("plug")}</span>
      <div class="banner-text"><b>서버에 연결할 수 없어요</b><small>${esc(ctx.error)}</small></div>
      <button class="btn sm blue" data-act="b-settings">설정</button>
      <button class="btn sm ghost" data-act="b-demo">데모</button>
    </div>` : "";
  });
}

document.addEventListener("click", (e) => {
  const act = e.target.closest(".banner [data-act]")?.dataset.act;
  if (act === "b-settings") go("settings");
  if (act === "b-demo") ctx.setDemo(true);
});

// ---------- 화면 확인용 주소 옵션 (예: ?demo=1&seed=all) ----------
function devFlags() {
  const q = new URLSearchParams(location.search);
  if (q.has("reset")) reset();
  if (q.has("theme")) document.documentElement.dataset.theme = q.get("theme");
  if (q.has("demo")) update({ demo: q.get("demo") !== "0" });
  if (q.has("seed") && state.demo) {
    // (데모 모드에서만) login: 로그인까지 / name: 이름까지 / all(기본): 목소리까지 만든 상태
    const lv = q.get("seed") || "all";
    const key = "이현서";
    const rec = { ...state.recorded };
    delete rec[key];
    update({
      account: { email: "hyunseo@example.com", token: "demo", demo: true },
      name: lv === "login" ? "" : "이현서",
      profile: lv === "all" || lv === "1" ? key : "",
      voice: lv === "login" ? "" : key,
      recorded: rec,
      demoProfiles: [{ name: key, emotions: ["neutral", "happy", "sad", "angry"] }],
    });
  }
  return q;
}

function afterBoot(q) {
  if (q.get("rec")) Record.preview(q.get("rec"));
  if (q.get("samples")) Live.demoSamples(+q.get("samples"));
  if (q.has("expand")) setTimeout(() => document.querySelector(".more-btn")?.click(), 2500);
}

const NOTE = {
  expired: "로그인이 만료됐어요. 다시 로그인해 주세요",
  mode: "데모 모드가 바뀌어서 다시 로그인해야 해요",
  changed: "다른 기기에서 바꾼 내용을 불러왔어요",
};

async function boot() {
  const q = devFlags();
  const demoClass = () => document.body.classList.toggle("demo", !!state.demo);
  demoClass();
  subscribe(demoClass);
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
  // 서버 확인(대본·프로필·로그인)을 잠깐 기다렸다가 첫 화면을 그린다 (늦으면 그냥 시작)
  let acc = "offline";
  await Promise.race([
    checkAccount().then((r) => { acc = r; return refresh(); }), // 계정의 목소리를 먼저 받고 서버에 있는지 확인
    new Promise((r) => setTimeout(r, 3000)),
  ]);
  show(location.hash.slice(1));
  if (NOTE[acc]) toast(NOTE[acc], acc === "changed" ? "ok" : "");
  afterBoot(q);
}

boot();
