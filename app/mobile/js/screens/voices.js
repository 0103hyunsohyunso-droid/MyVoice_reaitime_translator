// 목소리 고르기 시트: 서버에 있는 프로필 중에서 통역에 쓸 목소리를 고른다 (웹 앱의 프로필 선택과 같은 역할)
// 기본(시험용) 목소리(preset): 녹음 공개에 동의한 사람의 공개 음성 자료로 서버가 미리 학습해 둔 목소리.
//   변환이 잘 되는지 남의 목소리로 확인해 보는 용도 → '진짜 목소리 듣기'(학습에 안 쓴 그 사람의 실제 녹음)로 비교.
//   이 목소리를 골라도 목소리를 모으지 않는다 (서버 app.live.learn_target). 사용자가 녹음한 남의 목소리(예: 엄마)는
//   골라 쓰면 그 사람이 말할 때 모은다 (api.js learnOn).
import { state, update } from "../store.js";
import { remember } from "../account.js";
import { serverBase } from "../api.js";
import { EMO, EMOS, emoName } from "../emo.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";
import { avColor, esc, sheet, toast } from "../ui.js";

// 화면에 보일 목소리 이름 (기본 목소리는 label)
export function voiceLabel(name, profiles) {
  const p = (profiles || []).find((x) => x.name === name);
  return (p?.preset && p.label) || name;
}

function presetSub(p) {
  const bits = ["공개 녹음"];
  if (p.train_minutes) bits.push(`${p.train_minutes}분 학습`);
  bits.push("내 목소리는 안 모아요");
  return bits.map(esc).join(" · ");
}

let player = null, playing = "";
function playSample(name, btn) {
  if (player) {
    player.pause();
    const was = playing;
    document.querySelectorAll(".sample-btn.on").forEach((b) => b.classList.remove("on"));
    player = null;
    if (was === name) return;                       // 같은 버튼을 다시 누르면 멈춤
  }
  const a = new Audio(serverBase() + "/api/profiles/" + encodeURIComponent(name) + "/sample");
  player = a;
  playing = name;
  btn.classList.add("on");
  a.onended = () => { btn.classList.remove("on"); if (player === a) player = null; };
  a.play().catch(() => { btn.classList.remove("on"); player = null; toast("진짜 목소리를 불러오지 못했어요", "error"); });
}

// 목소리 맞추기 남은 시간 글자 (서버 /api/voice/ready 결과)
// 아직 못 쓰는 목소리 표시 (서버 /api/profiles): 맞추는 중 · 맞추기 전(고르면 맞추기 시작) · 여러 번 실패(다시 녹음)
const tuneTag = (p) => p.tuning ? ` <small class="tag-tuning">맞추는 중</small>`
  : p.untuned ? ` <small class="tag-tuning">맞추기 전</small>`
  : p.tune_failed ? ` <small class="tag-tuning">다시 녹음</small>` : "";

export function tuneLeft(t) {
  if ((t.elapsed_s || 0) >= (t.expected_s || 240)) return "거의 다 됐어요";
  const m = Math.round((t.left_s || 0) / 60);
  return m >= 2 ? `약 ${m}분 남았어요` : "1분쯤 남았어요";
}

export async function voiceSheet(ctx) {
  await ctx.refresh();
  const list = [...ctx.profiles].sort((a, b) => !!b.preset - !!a.preset);   // 기본 목소리를 맨 앞에
  const row = (p) => {
    const on = p.name === state.profile;
    const shown = p.preset ? (p.label || p.name) : p.name;
    const sub = p.preset ? presetSub(p)
      : EMOS.filter((e) => (p.emotions || []).includes(e)).map((e) => `<i class="dot-e c-${EMO[e].color}"></i>${emoName(e)}`).join(" ");
    const btn = `<button class="choice ${on ? "on" : ""}" data-v="${esc(p.name)}">
      <span class="avatar" style="--av:${avColor(p.name)}">${p.preset ? icon("speaker") : esc([...p.name][0])}</span>
      <span class="choice-main"><b>${esc(shown)}${p.preset ? ` <small class="tag-preset">기본</small>`
        : p.name === state.voice ? " <small>내 녹음</small>" : ""}${tuneTag(p)}</b>
        <span class="choice-sub">${sub}</span></span>
      ${on ? `<span class="choice-check">${icon("check")}</span>` : ""}
    </button>`;
    if (!p.preset) return btn;
    return `<div class="choice-preset">${btn}
      ${p.sample ? `<button class="btn sm ghost sample-btn" data-sample="${esc(p.name)}">${icon("play")}진짜 목소리 듣기</button>` : ""}
      ${p.source ? `<p class="preset-src">${esc(p.source)}</p>` : ""}</div>`;
  };
  const rows = list.length ? list.map(row).join("")
    : `<p class="empty-note">${ctx.online === false ? "서버에 연결할 수 없어요" : "서버에 만들어진 목소리가 없어요"}</p>`;
  const s = sheet(`
    <h3 class="sheet-title">어떤 목소리로 말할까요?</h3>
    <p class="sheet-sub">서버에 있는 목소리 프로필이에요. 고른 목소리는 계정에 저장돼요.
      ${list.some((p) => p.preset) ? "<b>기본</b> 목소리는 공개 녹음으로 미리 학습한 시험용 목소리예요. 진짜 목소리와 비교해 보세요." : ""}</p>
    <div class="choices">${rows}</div>`, { onClose: () => { player?.pause(); player = null; } });
  s.el.addEventListener("click", (e) => {
    const sb = e.target.closest("[data-sample]");
    if (sb) return playSample(sb.dataset.sample, sb);
    const b = e.target.closest("[data-v]");
    if (!b) return;
    const v = b.dataset.v;
    s.close();
    if (v === state.profile) return;
    update({ profile: v });
    remember({ profile: v });
    sfx("next");
    if (list.find((p) => p.name === v)?.preset) toast("기본 목소리로 통역해요. 이 목소리일 때는 내 목소리를 모으지 않아요");
    ctx.go(ctx.current() === "settings" ? "settings" : "live");
  });
}
