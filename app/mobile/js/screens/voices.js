// 목소리 고르기 시트: 서버에 있는 프로필 중에서 통역에 쓸 목소리를 고른다 (웹 앱의 프로필 선택과 같은 역할)
import { state, update } from "../store.js";
import { remember } from "../account.js";
import { EMO, EMOS, emoName } from "../emo.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { avColor, esc, sheet } from "../ui.js";

export async function voiceSheet(ctx) {
  await ctx.refresh();
  const list = ctx.profiles;
  const rows = list.length ? list.map((p) => `
    <button class="choice ${p.name === state.profile ? "on" : ""}" data-v="${esc(p.name)}">
      <span class="avatar" style="--av:${avColor(p.name)}">${esc([...p.name][0])}</span>
      <span class="choice-main"><b>${esc(p.name)}${p.name === state.voice ? " <small>내 녹음</small>" : ""}</b>
        <span class="choice-sub">${EMOS.filter((e) => (p.emotions || []).includes(e)).map((e) =>
          `<i class="dot-e c-${EMO[e].color}"></i>${emoName(e)}`).join(" ")}</span></span>
      ${p.name === state.profile ? `<span class="choice-check">${icon("check")}</span>` : ""}
    </button>`).join("")
    : `<p class="empty-note">${ctx.online === false ? "서버에 연결할 수 없어요" : "서버에 만들어진 목소리가 없어요"}</p>`;
  const s = sheet(`
    <h3 class="sheet-title">어떤 목소리로 말할까요?</h3>
    <p class="sheet-sub">서버에 있는 목소리 프로필이에요. 고른 목소리는 계정에 저장돼요.</p>
    <div class="choices">${rows}</div>`);
  s.el.addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    const v = b.dataset.v;
    s.close();
    if (v === state.profile) return;
    update({ profile: v });
    remember({ profile: v });
    sfx("next");
    ctx.go(ctx.current() === "settings" ? "settings" : "live");
  });
}
