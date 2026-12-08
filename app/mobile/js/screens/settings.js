// 설정: 계정, 목소리(고르기·다시 녹음), 통역 옵션, 효과음, 서버 주소·데모 모드
// 로그인 전에도 열 수 있다 (설치형 앱은 로그인 전에 서버 주소부터 넣어야 하므로)
import { state, update } from "../store.js";
import { api, learnOn, serverBase } from "../api.js";
import { signOut } from "../account.js";
import { EMO, EMOS, emoName } from "../emo.js";
import { sfx } from "../sfx.js";
import { listSinks, setSink, sinkSupported, sinksLocked, unlockDevices } from "../audio.js";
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
        ${state.profile ? `${toggle("learn", "쓸수록 목소리 닮아 가기",
          "통역하는 동안 지금 고른 목소리의 주인이 말한 깨끗한 부분만 서버에 모아, 1분·3분·10분이 모일 때마다 자동으로 다시 학습해요. 더 닮았을 때만 바꿔요. 동시통역·문장 단위 모두 모아요.",
          state.learn)}
        <div class="card learn-card" ${state.learn ? "" : "hidden"}>
          <div id="learn-status" class="hint tight">불러오는 중…</div>
          <button class="btn sm ghost" data-act="learn-del">모은 목소리 지우기</button>
        </div>` : ""}
      </section>` : ""}

      <section class="group">
        <h2>통역 옵션</h2>
        ${toggle("plain", "평문 모드 (시험)", "감정 기능을 끄고, 녹음은 평온한 대본만 해요. 통역은 동시통역만 써요. 감정 때문에 목소리가 달라지는지 확인하는 시험이에요.", state.plain)}
        ${state.plain ? "" : toggle("transfer", "감정·운율 반영", "끄면 평온한 목소리로만 말해요. 효과를 비교하는 실험용이에요.", state.transfer)}
        ${toggle("stream", "바로바로 재생", "만들어지는 대로 조금씩 재생해서 첫 소리가 빨라요.", state.stream)}
        ${toggle("evaluate", "평가 지표 계산", "목소리 닮은 정도와 감정 전달을 기록해요. 대신 조금 느려져요.", state.evaluate)}
        ${state.plain ? "" : `<div class="card">
          <b>감정 직접 고르기</b>
          <p class="hint tight">인식이 틀릴 때 시연용으로 고정해요.</p>
          <div class="seg">${["", ...EMOS].map((e) => `
            <button class="seg-btn ${state.emotion === e ? "on" : ""} ${e ? "c-" + EMO[e].color : ""}" data-emo="${e}">${e ? emoName(e) : "자동"}</button>`).join("")}</div>
        </div>`}
      </section>

      <section class="group">
        <h2>소리</h2>
        ${toggle("sound", "효과음", "맞았을 때, 녹음을 시작하고 끝낼 때 짧은 소리가 나요.", state.sound)}
        ${sinkSupported() ? `<div class="card">
          <label class="field"><span>통역 소리가 나가는 곳</span>
            <select class="input" id="sink"><option value="">기본 (이어폰·스피커)</option></select></label>
          <p class="hint">화상회의(Meet·Zoom) 상대에게 내 목소리 통역을 들려주려면: BlackHole 같은 '가상 오디오 장치'를 설치하고 여기서 고른 뒤,
            회의 앱의 마이크도 같은 장치로 바꾸세요. 그동안 통역 소리는 내 귀에는 안 들려요.</p>
          <p class="hint" id="sink-note" hidden></p>
        </div>` : ""}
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

  // 쓸수록 닮아 가기: 켤 때 한 번 더 확인 (목소리는 생체 정보라 서버에 쌓이는 걸 알고 켜야 함)
  const learnBox = q("#learn");
  const loadLearn = async () => {
    const el = q("#learn-status");
    if (!el || !state.profile) return;
    try {
      const st = await api().learnStatus(state.profile);
      el.innerHTML = st.learnable === false
        ? `<b>${esc(state.profile)}</b> 목소리는 모으지 않아요 (기본 목소리·전용 학습 목소리). 내가 녹음한 목소리를 고르면 모여요.`
        : `<b>${esc(state.profile)}</b> 목소리 · ${learnText(st)}`;
    } catch (e) {
      el.textContent = "상태를 불러오지 못했어요: " + e.message;
    }
  };
  if (learnBox) {
    if (state.learn) loadLearn();
    learnBox.onchange = (e) => {
      if (!e.target.checked) {
        update({ learn: false });
        q(".learn-card").hidden = true;
        return toast("이제 모으지 않아요. 모은 목소리는 지우기 전까지 남아 있어요");
      }
      e.target.checked = false;
      const s = sheet(`
        <h3 class="sheet-title">목소리를 모아도 될까요?</h3>
        <p class="sheet-sub">통역하는 동안 지금 고른 목소리(<b>${esc(state.profile || "")}</b>)의 주인이 말한 소리 중 깨끗한 부분만 서버(profiles 폴더)에 저장해서, 그 목소리를 더 닮게 학습해요. 동시통역·문장 단위 모두 모아요.</p>
        <p class="sheet-sub">· 고른 목소리 주인이 아닌 사람의 말은 버려요. 다른 사람 목소리를 골랐다면, 내(<b>${esc(state.voice || "계정 주인")}</b>) 목소리에 더 가까운 말도 버려요.<br>
          · 다른 사람 목소리를 모을 때는 <b>그 사람에게 먼저 동의를 받아</b> 주세요. 목소리는 생체 정보예요.<br>
          · 스피커로 나온 영어가 마이크에 섞이는지 재서, 섞이면 영어가 나오는 동안은 저장하지 않아요. 이어폰을 끼면 더 많이 모여요.<br>
          · 주변이 시끄러우면 버려요. 최대 10분까지만 모으고, 언제든 끄고 지울 수 있어요.</p>
        <button class="btn green block" data-act="yes">동의하고 켜기</button>
        <button class="btn ghost block" data-act="no">취소</button>`);
      s.el.addEventListener("click", (ev) => {
        const act = ev.target.closest("[data-act]")?.dataset.act;
        if (!act) return;
        s.close();
        if (act !== "yes") return;
        update({ learn: true });
        learnBox.checked = true;
        q(".learn-card").hidden = false;
        loadLearn();
        if (learnOn() && state.profile !== state.voice)
          toast(`${state.profile} 목소리로 모아요. ${state.profile} 님이 말할 때만 모여요`);
      });
    };
  }
  q('[data-act="learn-del"]')?.addEventListener("click", () => {
    const s = sheet(`
      <h3 class="sheet-title">모은 목소리를 지울까요?</h3>
      <p class="sheet-sub"><b>${esc(state.profile || "")}</b> 목소리로 통역하며 모은 소리와 그걸로 학습한 모델을 서버에서 지워요. 되돌릴 수 없어요. 목소리 만들기 때 녹음한 소리는 그대로 남아요.</p>
      <button class="btn red block" data-act="yes">지우기</button>
      <button class="btn ghost block" data-act="no">취소</button>`);
    s.el.addEventListener("click", async (ev) => {
      const act = ev.target.closest("[data-act]")?.dataset.act;
      if (!act) return;
      s.close();
      if (act !== "yes") return;
      try {
        await api().learnDelete(state.profile);
        toast("모은 목소리를 지웠어요", "ok");
        loadLearn();
      } catch (e) {
        toast("지우지 못했어요: " + e.message, "error");
      }
    });
  });

  for (const k of ["transfer", "stream", "evaluate"]) {
    const box = q("#" + k);
    if (box) box.onchange = (e) => update({ [k]: e.target.checked });
  }
  q("#plain").onchange = (e) => {
    update({ plain: e.target.checked });
    toast(e.target.checked ? "평문 모드: 평온 대본만 녹음하고 동시통역만 써요" : "평문 모드를 껐어요. 감정 기능을 다시 써요");
    ctx.go("settings");                               // 감정 옵션을 숨기거나 다시 보이게 새로 그림
  };
  q("#sound").onchange = (e) => { update({ sound: e.target.checked }); sfx("correct"); };
  fillSinks(q);
  const seg = q(".seg");
  if (seg) seg.onclick = (e) => {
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

// 모은 양·학습 상태를 한두 줄로 (서버 voice_learn.status)
const mmss = (s) => `${Math.floor(s / 60)}분 ${String(Math.round(s % 60)).padStart(2, "0")}초`;
function learnText(st) {
  const got = `모은 목소리 <b>${mmss(st.seconds)}</b> (${st.clips}개)`;
  const next = st.next_s ? ` · 다음 학습은 ${mmss(st.next_s)}가 모이면` : ` · 최대 ${mmss(st.max_s)}까지 다 모았어요`;
  const last = st.last || {};
  const sc = last.scores ? Object.values(last.scores) : [];
  const say = {
    idle: st.seconds ? "모으는 중이에요." : "아직 모은 목소리가 없어요. 이 목소리로 통역하며 목소리 주인이 말하면 모여요.",
    training: "모은 목소리로 학습 중이에요 (보통 3~5분).",
    trained: `더 닮은 '${last.chosen}' 설정으로 바꿨어요. 닮은 정도 ${sc[0]} → <b>${last.scores?.[last.chosen]}</b> (모은 내 목소리와 비교, 높을수록 닮음).`,
    kept: `새로 만든 설정들이 덜 닮아서 지금 설정을 그대로 써요 (닮은 정도 ${last.scores?.[last.chosen]}).`,
    failed: "학습에 실패했어요. 다음 단계에서 다시 시도해요.",
    stopped: "학습이 중간에 멈췄어요. 다음 단계에서 다시 시도해요.",
  }[st.status] || "";
  return `${got}${next}<br>${say}`;
}

// 설정 '통역 소리가 나가는 곳': 이 컴퓨터의 소리 출력 장치 목록 (12-08)
async function fillSinks(q) {
  const sel = q("#sink");
  if (!sel) return;
  const outs = await listSinks();
  let cur = state.sink;
  if (cur && !outs.some((d) => d.id === cur)) {                 // 장치 id 가 바뀌었으면 이름으로 다시 찾음
    cur = outs.find((d) => d.named && d.label === state.sinkLabel)?.id || "";
    if (cur) update({ sink: cur });
  }
  const locked = sinksLocked(outs);
  sel.innerHTML = `<option value="">기본 (이어폰·스피커)</option>` +
    outs.map((d) => `<option value="${esc(d.id)}">${esc(d.label)}</option>`).join("") +
    (locked ? `<option value="__find">다른 장치 보기 (마이크 허용)</option>` : "");
  sel.value = cur;
  const note = q("#sink-note");
  const msg = locked ? "BlackHole · 이어폰 같은 다른 장치는 크롬이 마이크 허용 전에는 숨겨요. 목록에서 '다른 장치 보기'를 눌러 허용해 주세요."
    : state.sink && !cur ? `고른 장치(${state.sinkLabel || "이름 없음"})가 지금 없어서 기본으로 나가요.` : "";
  note.textContent = msg;
  note.hidden = !msg;
  sel.onchange = async () => {
    if (sel.value === "__find") {                               // 마이크를 허용받고 목록을 다시 채움
      sel.value = cur;
      if (await unlockDevices()) fillSinks(q);
      else toast("마이크를 허용해야 다른 장치가 보여요", "error");
      return;
    }
    const label = sel.value ? sel.selectedOptions[0].textContent : "";
    update({ sink: sel.value, sinkLabel: label });
    setSink(sel.value);
    toast(sel.value ? `통역 소리를 '${label}'(으)로 보내요` : "통역 소리를 기본(이어폰·스피커)으로 보내요");
  };
}
