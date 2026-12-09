// 로그인 / 가입: 서버 계정(app/accounts.py). 로그인하면 계정에 저장된 이름·목소리를 불러온다.
// 데모 모드에서는 서버가 없으니 형식만 맞으면 들어간다.
import { state } from "../store.js";
import { signIn } from "../account.js";
import { sfx } from "../sfx.js";
import { icon } from "../icons.js";

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const MIN_PW = 6;

export function render(view, ctx) {
  let signup = false;
  view.innerHTML = `<div class="auth">
    <div class="banner-slot"></div>
    <div class="brand">
      <img class="brand-logo" src="icons/logo-mark.png" alt="" width="132" height="104">
      <h1 class="wordmark" aria-label="MyVoice"><span class="wm wm-my"></span><span class="wm wm-voice"></span></h1>
      <p>내 목소리 그대로, 여러 나라 말로</p>
    </div>
    <form class="auth-form" novalidate>
      <h2 class="auth-title">로그인</h2>
      <input class="input" id="email" type="email" inputmode="email" autocomplete="username" autocapitalize="off"
        spellcheck="false" placeholder="이메일">
      <input class="input" id="pw" type="password" autocomplete="current-password" placeholder="비밀번호 (${MIN_PW}자 이상)">
      <p class="field-err" role="alert" hidden></p>
      <button class="btn green block" type="submit">로그인</button>
      <button class="link-btn" type="button" data-act="mode">계정이 없나요? <b>가입하기</b></button>
    </form>
    <p class="auth-note">${state.demo
      ? "데모 모드예요. 서버 없이 둘러보는 중이라 아무 이메일이나 들어가요."
      : "가입하면 이름과 목소리가 계정에 저장돼서, 다른 휴대폰에서 로그인해도 이어져요."}</p>
    <button class="link-btn small" type="button" data-act="settings">${icon("gear")}<span>서버 설정</span></button>
  </div>`;

  const form = view.querySelector("form");
  const email = view.querySelector("#email");
  const pw = view.querySelector("#pw");
  const err = view.querySelector(".field-err");
  const submit = form.querySelector('[type="submit"]');
  const modeBtn = view.querySelector('[data-act="mode"]');

  function fail(msg, input) {
    err.textContent = msg;
    err.hidden = false;
    [email, pw].forEach((i) => i.classList.toggle("bad", i === input));
    form.classList.remove("shake");
    void form.offsetWidth; // 애니메이션 다시 시작
    form.classList.add("shake");
    sfx("wrong");
    input?.focus();
  }

  function setMode(s) {
    signup = s;
    view.querySelector(".auth-title").textContent = signup ? "계정 만들기" : "로그인";
    submit.textContent = signup ? "가입하기" : "로그인";
    pw.autocomplete = signup ? "new-password" : "current-password";
    modeBtn.innerHTML = signup ? "이미 계정이 있나요? <b>로그인</b>" : "계정이 없나요? <b>가입하기</b>";
    err.hidden = true;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (submit.disabled) return;
    const v = email.value.trim();
    if (!EMAIL.test(v)) return fail("이메일 형식을 확인해 주세요", email);
    if (pw.value.length < MIN_PW) return fail(`비밀번호를 ${MIN_PW}자 이상 입력해 주세요`, pw);
    submit.disabled = true;
    submit.textContent = signup ? "가입하는 중…" : "로그인하는 중…";
    try {
      await signIn(signup ? "signup" : "login", v, pw.value);
    } catch (e2) {
      submit.disabled = false;
      setMode(signup);
      if (e2.status === 409) { setMode(false); return fail(e2.message, pw); } // 이미 가입됨 → 로그인으로
      return fail(e2.message, e2.status === 401 ? pw : null);
    }
    sfx("next");
    await ctx.refresh(); // 서버에 내 목소리가 아직 있는지 확인
    ctx.go();
  });
  [email, pw].forEach((i) => i.addEventListener("input", () => { i.classList.remove("bad"); err.hidden = true; }));
  modeBtn.onclick = () => setMode(!signup);
  view.querySelector('[data-act="settings"]').onclick = () => ctx.go("settings");
}
