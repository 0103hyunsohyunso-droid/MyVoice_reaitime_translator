// 기능 고르기 (로그인 뒤 첫 화면, 12-08): 실시간 통역 / 영상 더빙.
// 고른 기능은 이 기기에 기억해서(state.feature) 다음에 열면 바로 그 화면으로 간다.
// 각 화면 위쪽의 집 단추로 언제든 여기로 돌아와 바꿀 수 있다.
import { state, update } from "../store.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { avColor, esc } from "../ui.js";

export function render(view, ctx) {
  const name = state.name || (state.account?.email || "").split("@")[0];
  const voiceReady = !!state.profile;
  view.innerHTML = `<div class="home">
    <header class="appbar">
      <span class="avatar" style="--av:${avColor(name)}">${esc([...name][0] || "?")}</span>
      <span class="appbar-title"><img class="appbar-logo" src="icons/logo-mark.png" alt="" width="28" height="22"><span><span class="t-my">My</span><span class="t-voice">Voice</span></span></span>
      <span class="spacer"></span>
      <span class="demo-pill demo-only">데모</span>
      <button class="icon-btn" data-act="settings" aria-label="설정">${icon("gear")}</button>
    </header>
    <div class="banner-slot"></div>
    <div class="page">
      <div class="home-hello">
        <h1>${name ? `${esc(name)}님, ` : ""}무엇을 할까요?</h1>
        <p class="muted">나중에 위쪽 ${icon("home")} 단추로 언제든 바꿀 수 있어요.</p>
      </div>
      <button class="feat-card c-blue${state.feature === "live" ? " last" : ""}" data-f="live">
        <span class="feat-ico">${icon("mic")}</span>
        <span class="feat-text">
          <b>실시간 통역</b>
          <span>말하면 바로 <em>내 목소리</em>로 다른 나라 말이 나와요. 영상 통화·회의에도 쓸 수 있어요.</span>
          <small>${voiceReady ? `${icon("check")}내 목소리 준비됨` : `${icon("timer")}처음 한 번 1분쯤 녹음해요`}</small>
        </span>
        <span class="feat-go">${icon("chevRight")}</span>
      </button>
      <button class="feat-card c-purple${state.feature === "dub" ? " last" : ""}" data-f="dub">
        <span class="feat-ico">${icon("film")}</span>
        <span class="feat-text">
          <b>영상 더빙</b>
          <span>영상을 올리면 나오는 사람을 <em>목소리로 나눠서</em>, 사람마다 자기 목소리 그대로 다른 나라 말로 바꿔요.</span>
          <small>${icon("check")}녹음 없이 바로 · 영상 길이의 4~5배쯤 걸림</small>
        </span>
        <span class="feat-go">${icon("chevRight")}</span>
      </button>
      <p class="hint center">두 기능 모두 영어 · 중국어 · 일본어 · 스페인어 · 프랑스어 · 독일어로 바꿀 수 있어요.</p>
    </div>
  </div>`;

  // #view 는 모든 화면이 같이 쓰는 그릇이라 듣기는 이 화면의 뿌리(.home)에 단다 (화면이 바뀌면 같이 사라짐)
  view.firstElementChild.addEventListener("click", (e) => {
    const b = e.target.closest("[data-f],[data-act]");
    if (!b) return;
    if (b.dataset.act === "settings") return ctx.go("settings");
    sfx("next");
    update({ feature: b.dataset.f });
    ctx.go();
  });
}
