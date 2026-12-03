// 설정: 계정, 목소리(고르기·다시 녹음), 통역 옵션, 효과음, 서버 주소·데모 모드
// 로그인 전에도 열 수 있다 (설치형 앱은 로그인 전에 서버 주소부터 넣어야 하므로)
import { state, update } from "../store.js";
import { serverBase } from "../api.js";
import { signOut } from "../account.js";
import { EMO, EMOS, emoName } from "../emo.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { avColor, esc, sheet, toast } from "../ui.js";
import { stopLive } from "./live.js";
import { voiceSheet } from "./voices.js";

const toggle = (id, title, desc, on) => `
  <label class="card toggle-row" for="${id}">
    <div><b>${title}</b><p>${desc}</p></div>
    <span class="switch"><input type="checkbox" id="${id}" ${on ? "checked" : ""}><span></span></span>
  </label>`;

function connLine(ctx) {
  if (state.demo) return `<span class="conn demo">데모 모드로 보는 중</span>`;
  if (ctx.online) return `<span class="conn ok">${icon("check")}연결됨 · ${esc(serverBase())}</span>`;
  if (ctx.online === false) return `<span class="conn bad">${icon("close")}${esc(ctx.error || "연결 안 됨")}</span>`;
  return `<span class="conn">확인 중…</span>`;
}

export function render(view, ctx) {
  const served = /^https?:$/.test(location.protocol);
  const name = state.name || "이름 없음";
  const acc = state.account;
  view.innerHTML = `<div class="settings">
    <header class="appbar">
      <button class="icon-btn" data-act="back" aria-label="뒤로">${icon("back")}</button>
      <span class="appbar-title">설정</span>
    </header>
    <div class="page">
      <section class="group">
        <h2>내 계정</h2>
        ${acc ? `<div class="card me-card">
          <span class="avatar" style="--av:${avColor(state.name)}">${esc([...name][0])}</span>
          <div class="me-text"><b>${esc(name)}</b><small>${esc(acc.email)}${acc.demo ? " · 데모" : ""}</small></div>
          <button class="btn sm ghost" data-act="logout">로그아웃</button>
        </div>` : `<div class="card me-card">
          <span class="emo-dot c-gray">${icon("close")}</span>
          <div class="me-text"><b>로그인하지 않았어요</b><small>서버 주소를 확인한 뒤 로그인해 주세요</small></div>
          <button class="btn sm green" data-act="login">로그인</button>
        </div>`}
      </section>

      ${acc && state.name ? `<section class="group">
        <h2>목소리</h2>
        <div class="card me-card">
          <span class="emo-dot ${state.profile ? "c-green" : "c-gray"}">${icon(state.profile ? "check" : "mic")}</span>
          <div class="me-text"><b>${state.profile ? esc(state.profile) : "아직 목소리가 없어요"}</b>
            <small>${state.profile ? (state.profile === state.voice ? "지금 쓰는 목소리 · 내가 녹음함" : "지금 쓰는 목소리") : "녹음하면 내 목소리가 만들어져요"}</small></div>
          <button class="btn sm ghost" data-act="pick">바꾸기</button>
        </div>
        <button class="btn blue block" data-act="rerecord">${icon("mic")}<span>${state.voice ? "내 목소리 다시 녹음하기" : "내 목소리 녹음하기"}</span></button>
        <p class="hint">${state.voice
          ? `다시 녹음하면 내 프로필(<b>${esc(state.voice)}</b>)에 녹음이 더해지고 목소리를 새로 만들어요. 다른 사람의 프로필은 바뀌지 않아요.`
          : "아직 내가 녹음한 목소리가 없어요. 녹음하면 내 이름으로 새 프로필이 만들어져요."}</p>
      </section>` : ""}

      <section class="group">
        <h2>통역 옵션</h2>
        ${toggle("transfer", "감정·운율 반영", "끄면 평온한 목소리로만 말해요. 효과를 비교하는 실험용이에요.", state.transfer)}
        ${toggle("stream", "바로바로 재생", "만들어지는 대로 조금씩 재생해서 첫 소리가 빨라요.", state.stream)}
        ${toggle("evaluate", "평가 지표 계산", "목소리 닮은 정도와 감정 전달을 기록해요. 대신 조금 느려져요.", state.evaluate)}
        <div class="card">
          <b>감정 직접 고르기</b>
          <p class="hint tight">인식이 틀릴 때 시연용으로 고정해요.</p>
          <div class="seg">${["", ...EMOS].map((e) => `
            <button class="seg-btn ${state.emotion === e ? "on" : ""} ${e ? "c-" + EMO[e].color : ""}" data-emo="${e}">${e ? emoName(e) : "자동"}</button>`).join("")}</div>
        </div>
      </section>

      <section class="group">
        <h2>소리</h2>
        ${toggle("sound", "효과음", "맞았을 때, 녹음을 시작하고 끝낼 때 짧은 소리가 나요.", state.sound)}
      </section>

      <section class="group">
        <h2>서버</h2>
        <div class="card">
          <label class="field"><span>서버 주소</span>
            <input class="input" id="srv" inputmode="url" autocapitalize="off" autocorrect="off" spellcheck="false"
              placeholder="https://xxxx-8000.proxy.runpod.net" value="${esc(state.server)}"></label>
          <p class="hint">${served ? `비워 두면 지금 열린 주소(<b>${esc(location.origin)}</b>)를 써요.` : "앱에서는 RunPod 서버 주소가 꼭 필요해요."}</p>
          <div class="row"><button class="btn blue sm" data-act="test">연결 확인</button><div class="conn-line">${connLine(ctx)}</div></div>
        </div>
        ${toggle("demo", "데모 모드", "서버 없이 둘러봐요. 번역은 미리 준비된 예시예요.", state.demo)}
      </section>

      <section class="group">
        <h2>정보</h2>
        <div class="card about">
          <p><b>MyVoice</b> · 내 목소리로 말하는 실시간 통역 (연구 시연용 v0.2)</p>
          <p>계정은 서버(accounts.json)에 저장돼요. 비밀번호는 원래 글자 대신 암호화한 값만 저장해요.</p>
          <p>음성 합성 XTTS-v2는 비상업 라이선스예요. 상업적으로 배포할 수 없어요.</p>
          <p>녹음한 목소리는 서버의 profiles 폴더에 저장돼요. 녹음한 사람의 동의를 받고, 시연 후 지워 주세요.</p>
        </div>
      </section>
    </div>
  </div>`;

  const q = (s) => view.querySelector(s);
  const conn = () => (q(".conn-line").innerHTML = connLine(ctx));

  q('[data-act="back"]').onclick = () => (history.state?.fromApp ? history.back() : ctx.go());

  q('[data-act="login"]')?.addEventListener("click", () => ctx.go("login"));
  q('[data-act="pick"]')?.addEventListener("click", () => voiceSheet(ctx));
  q('[data-act="logout"]')?.addEventListener("click", () => {
    const s = sheet(`
      <h3 class="sheet-title">로그아웃할까요?</h3>
      <p class="sheet-sub">계정과 서버에 저장된 목소리는 지워지지 않아요. 다시 로그인하면 그대로 이어져요.</p>
      <button class="btn red block" data-act="yes">로그아웃</button>
      <button class="btn ghost block" data-act="no">취소</button>`);
    s.el.addEventListener("click", (e) => {
      const act = e.target.closest("[data-act]")?.dataset.act;
      if (!act) return;
      s.close();
      if (act === "yes") { stopLive(); signOut().then(() => ctx.go()); }
    });
  });

  // 다시 녹음: 내가 녹음한 프로필(voice)에만 더한다. 없으면 녹음 화면이 이름으로 새로 만든다.
  q('[data-act="rerecord"]')?.addEventListener("click", () => {
    stopLive();
    if (state.voice) {
      const rec = { ...state.recorded };
      delete rec[state.voice];
      update({ recorded: rec });
    }
    ctx.go("record");
  });

  for (const k of ["transfer", "stream", "evaluate"]) {
    q("#" + k).onchange = (e) => update({ [k]: e.target.checked });
  }
  q("#sound").onchange = (e) => { update({ sound: e.target.checked }); sfx("correct"); };
  q(".seg").onclick = (e) => {
    const b = e.target.closest("[data-emo]");
    if (!b) return;
    update({ emotion: b.dataset.emo });
    view.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("on", x === b));
  };

  const srv = q("#srv");
  const saveServer = async () => {
    const v = srv.value.trim();
    if (v && !/^https?:\/\//.test(v)) { sfx("wrong"); return toast("주소는 https:// 로 시작해야 해요", "error"); }
    if (v === state.server) return;
    update({ server: v });
    q(".conn-line").innerHTML = `<span class="conn">확인 중…</span>`;
    await ctx.refresh();
    conn();
  };
  srv.addEventListener("change", saveServer);
  srv.addEventListener("keydown", (e) => e.key === "Enter" && srv.blur());

  q('[data-act="test"]').onclick = async () => {
    const v = srv.value.trim();
    if (v && !/^https?:\/\//.test(v)) { sfx("wrong"); return toast("주소는 https:// 로 시작해야 해요", "error"); }
    if (v !== state.server) update({ server: v });
    q(".conn-line").innerHTML = `<span class="conn">확인 중…</span>`;
    await ctx.refresh();
    conn();
    if (state.demo) return;
    sfx(ctx.online ? "correct" : "wrong");
    if (ctx.online) toast("서버에 연결됐어요", "ok");
  };

  q("#demo").onchange = async (e) => {
    await ctx.setDemo(e.target.checked);
    conn();
  };
}
