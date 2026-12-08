// 화면 공통 도구: 글자 이스케이프, 알림(토스트), 아래에서 올라오는 시트, 축하 효과

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);

export function h(html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}

export const sign = (v, d = 1) => (v > 0 ? "+" : "") + Number(v || 0).toFixed(d);

const AV = ["#3E63DD", "#30A46C", "#8E4EC6", "#E5484D", "#0D74CE", "#AB6400"];
export function avColor(name = "") {
  let s = 0;
  for (const c of name) s = (s * 31 + c.codePointAt(0)) >>> 0;
  return AV[s % AV.length];
}

let toastTimer = 0;
export function toast(msg, type = "") {
  document.querySelector(".toast")?.remove();
  const el = h(`<div class="toast ${type}" role="status">${esc(msg)}</div>`);
  document.body.appendChild(el);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.remove(), 2800);
}

const layer = () => document.getElementById("overlay-root");

export function sheet(html, { onClose } = {}) {
  const bd = h(`<div class="backdrop"></div>`);
  const el = h(`<div class="sheet" role="dialog" aria-modal="true"><div class="grab"></div>${html}</div>`);
  const key = (e) => e.key === "Escape" && close();
  function close() {
    bd.remove(); el.remove();
    document.removeEventListener("keydown", key);
    onClose?.();
  }
  bd.addEventListener("click", close);
  document.addEventListener("keydown", key);
  layer().append(bd, el);
  return { el, close };
}

export function confetti(n = 36) {
  const colors = ["#3E63DD", "#8E4EC6", "#A5B6FF", "#30A46C", "#F5B524"];
  const box = h(`<div class="confetti" aria-hidden="true"></div>`);
  for (let i = 0; i < n; i++) {
    const p = document.createElement("i");
    p.style.left = Math.random() * 100 + "%";
    p.style.background = colors[i % colors.length];
    p.style.animationDelay = Math.random() * 0.5 + "s";
    p.style.animationDuration = 1.8 + Math.random() * 1.4 + "s";
    p.style.setProperty("--r", Math.round(Math.random() * 720 - 360) + "deg");
    p.style.setProperty("--dx", Math.round(Math.random() * 120 - 60) + "px");
    box.appendChild(p);
  }
  document.body.appendChild(box);
  setTimeout(() => box.remove(), 3800);
}
