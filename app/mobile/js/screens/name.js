// 이름 입력: 목소리 프로필 이름이 된다. 서버에 같은 이름의 프로필이 이미 있으면
// "그 목소리로 바로 시작" 또는 "새 이름(이름_2)으로 내 목소리 녹음" 중에 고른다.
import { state, update, safeName, freeKey } from "../store.js";
import { remember, signOut } from "../account.js";
import { flowPct } from "../script.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { esc, sheet } from "../ui.js";

const withTimeout = (p, ms) => Promise.race([p, new Promise((r) => setTimeout(r, ms))]);

export function render(view, ctx) {
  view.innerHTML = `<div class="flow">
    <header class="flow-top">
      <button class="icon-btn" data-act="back" aria-label="로그아웃하고 처음으로">${icon("back")}</button>
      <div class="progress"><i style="width:${flowPct(1)}%"></i></div>
    </header>
    <form class="flow-body" novalidate>
      <h1 class="flow-title">이름이 뭐예요?</h1>
      <p class="flow-sub">내 목소리 프로필 이름으로 쓰여요.</p>
      <input class="input big" id="name" maxlength="20" autocomplete="name" placeholder="예: 이현서" value="${esc(state.name)}">
      <button type="submit" hidden></button>
    </form>
    <footer class="flow-foot">
      <button class="btn green block" data-act="next" ${state.name ? "" : "disabled"}>계속</button>
    </footer>
  </div>`;

  const input = view.querySelector("#name");
  const next = view.querySelector('[data-act="next"]');
  input.addEventListener("input", () => (next.disabled = !input.value.trim()));
  setTimeout(() => input.focus(), 50);

  async function submit() {
    const name = input.value.trim();
    if (!name || next.disabled) return;
    next.disabled = true;
    next.textContent = "확인 중…";
    await withTimeout(ctx.refresh(), 5000); // 서버의 프로필 목록 최신으로
    next.disabled = false;
    next.textContent = "계속";
    update({ name });
    remember({ name });
    sfx("next");
    const base = safeName(name);
    const taken = new Set(ctx.profiles.map((p) => p.name));
    if (state.voice) return ctx.go("record");          // 이미 내 녹음이 있는 계정 → 이어서
    if (!taken.has(base)) return startRecording(ctx, base);
    existingSheet(ctx, name, base, freeKey(base, taken));
  }

  view.querySelector("form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  next.onclick = submit;
  view.querySelector('[data-act="back"]').onclick = () => signOut().then(() => ctx.go());
}

function startRecording(ctx, key) {
  update({ voice: key, profile: "" });
  remember({ voice: key, profile: "" });
  ctx.go("record");
}

function existingSheet(ctx, name, base, fresh) {
  const p = ctx.profiles.find((x) => x.name === base);
  const s = sheet(`
    <h3 class="sheet-title">‘${esc(base)}’ 목소리가 이미 있어요</h3>
    <p class="sheet-sub">서버에 같은 이름으로 만든 목소리가 있어요${p?.emotions?.length ? ` (감정 ${p.emotions.length}가지)` : ""}.
      그대로 쓰거나, 내 목소리를 새로 녹음해서 ‘${esc(fresh)}’ 로 만들 수 있어요.</p>
    <button class="btn green block" data-act="use">이 목소리로 시작하기</button>
    <button class="btn ghost block" data-act="new">새로 녹음하기 (${esc(fresh)})</button>`);
  s.el.addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (!act) return;
    s.close();
    if (act === "use") {
      update({ profile: base });
      remember({ profile: base });
      sfx("correct");
      ctx.go("live");
    } else startRecording(ctx, fresh);
  });
}
