// 떠 있는 작은 창 (12-08): 컴퓨터 크롬·엣지의 Document Picture-in-Picture 로, 다른 앱 위에 늘 떠 있는 작은 창.
// 통역(마이크 · 서버 연결 · 소리)은 원래 탭에서 그대로 돌아가고, 이 창은 상태 · 마지막 자막 · 시작/정지만 보여 준다.
// 창 위의 '탭으로 돌아가기' 버튼은 크롬이 붙여 준다. 휴대폰 브라우저 · 사파리 · 파이어폭스는 이 기능이 없어서 버튼을 숨긴다.
import { icon } from "./icons.js";

let win = null, el = null, opts = null, shown = 0;
export const miniSupported = () => "documentPictureInPicture" in window && window.isSecureContext;
export const miniWin = () => win;

// opts: { view() → 화면 값, langs() → [[코드, 이름]], cur() → 지금 언어, onToggle() 시작/정지, onLang(코드) → 바꿨으면 true,
//         sinks() → Promise<[{id, label}]> 소리 출력 장치 (없으면 고르기 숨김), curSink() → 지금 장치 id, onSink(id, 이름), onClose() }
export async function openMini(o) {
  if (win) return win;
  opts = o;
  const w = await window.documentPictureInPicture.requestWindow({ width: 340, height: 200 });
  // 원래 화면의 글꼴 · 색 · 다크 모드를 그대로 쓴다
  for (const n of document.querySelectorAll('link[rel="stylesheet"], style')) w.document.head.appendChild(n.cloneNode(true));
  if (document.documentElement.dataset.theme) w.document.documentElement.dataset.theme = document.documentElement.dataset.theme;
  w.document.title = "MyVoice";
  w.document.body.className = "mini-body";
  el = w.document.createElement("div");
  el.className = "mini";
  el.innerHTML = `
    <div class="mini-top">
      <span class="mini-st" data-k="idle"><span class="dot"></span><span class="st"></span></span>
      <label class="mini-lang"><span class="mini-src">자동 감지</span><span>→</span><select aria-label="통역 언어"></select></label>
    </div>
    <p class="mini-ko"></p>
    <p class="mini-en"></p>
    <div class="mini-bottom">
      <span class="mini-lvl" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
      <label class="mini-out" title="통역 소리가 나가는 곳" hidden>${icon("speaker")}<select aria-label="통역 소리가 나가는 곳"></select></label>
      <button class="mini-mic" data-act="mic" aria-label="통역 시작">${icon("mic")}</button>
    </div>`;
  w.document.body.appendChild(el);
  el.addEventListener("click", (e) => {
    if (e.target.closest("[data-act]")?.dataset.act === "mic") opts.onToggle();
  });
  el.querySelector(".mini-lang select").addEventListener("change", (e) => {
    if (!opts.onLang(e.target.value)) e.target.value = opts.cur();   // 통역 중에는 못 바꿈
  });
  // 통역 소리가 나가는 곳 (BlackHole · Mac 스피커 · 이어폰 …). 통역 중에도 바로 바뀜
  const out = el.querySelector(".mini-out select");
  out.addEventListener("change", () => opts.onSink(out.value, out.value ? out.selectedOptions[0].textContent : ""));
  out.addEventListener("pointerdown", fillOut);                     // 열 때마다 장치 목록을 새로 (이어폰을 꽂았을 수 있음)
  navigator.mediaDevices?.addEventListener?.("devicechange", fillOut);
  fillOut();
  w.addEventListener("pagehide", () => {
    navigator.mediaDevices?.removeEventListener?.("devicechange", fillOut);
    win = null;
    el = null;
    opts?.onClose?.();
  });
  win = w;
  shown = 0;
  updateMini();
  return w;
}

async function fillOut() {
  if (!el || !opts?.sinks) return;
  const box = el.querySelector(".mini-out");
  const list = await opts.sinks();
  if (!el || !list) return;                         // 기다리는 사이 창이 닫힘 · 이 브라우저는 못 바꿈
  const sel = box.querySelector("select");
  const key = JSON.stringify(list);
  if (sel.dataset.list !== key) {
    sel.dataset.list = key;
    sel.innerHTML = `<option value="">기본 출력</option>` +
      list.map((d) => `<option value="${d.id.replace(/"/g, "&quot;")}"></option>`).join("");
    list.forEach((d, i) => { sel.options[i + 1].textContent = d.label; });   // 장치 이름은 글자로만 넣음
  }
  const cur = opts.curSink();
  sel.value = list.some((d) => d.id === cur) ? cur : "";
  box.hidden = false;
}

export function closeMini() {
  win?.close();
}

// 원래 탭에서 상태 · 자막 · 언어가 바뀔 때마다 부른다
export function updateMini() {
  if (!el || !opts) return;
  const v = opts.view();
  const st = el.querySelector(".mini-st");
  st.dataset.k = v.status;
  st.querySelector(".st").textContent = v.statusText;
  const sel = el.querySelector(".mini-lang select");
  const langs = opts.langs();
  if (sel.dataset.list !== JSON.stringify(langs)) {
    sel.dataset.list = JSON.stringify(langs);
    sel.innerHTML = langs.map(([k, n]) => `<option value="${k}">${n}</option>`).join("");
  }
  sel.value = opts.cur();
  sel.disabled = v.live;
  el.querySelector(".mini-src").textContent = v.src || "자동 감지";
  el.querySelector(".mini-ko").textContent = v.ko || (v.live ? "" : "말하면 바로 통역해요");
  el.querySelector(".mini-en").textContent = v.en || "";
  const out = el.querySelector(".mini-out select");
  if (out.options.length) out.value = [...out.options].some((o) => o.value === opts.curSink()) ? opts.curSink() : "";
  const mic = el.querySelector(".mini-mic");
  mic.classList.toggle("on", v.live);
  mic.innerHTML = icon(v.live ? "stop" : "mic");
  mic.setAttribute("aria-label", v.live ? "통역 멈추기" : "통역 시작");
}

// 마이크 크기 (0~1): 막대 5개
export function levelMini(l) {
  if (!el) return;
  shown = Math.max(l, shown * 0.8);
  el.querySelectorAll(".mini-lvl i").forEach((b, i) => b.classList.toggle("on", shown > 0.03 + i * 0.07));
}
