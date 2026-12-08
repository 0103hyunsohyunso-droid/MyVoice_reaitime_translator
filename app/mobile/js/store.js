// 앱 상태: 로그인·이름·녹음 진행·설정을 이 기기(localStorage)에 저장한다.
// 이름·목소리는 서버 계정에도 저장돼서(js/account.js) 다른 기기에서 로그인해도 이어진다.
// 저장이 막힌 환경(사생활 보호 모드 등)에서도 앱은 그대로 동작한다 (새로 열면 처음부터일 뿐).
const KEY = "myvoice.app.v2";
const DEFAULTS = {
  account: null,       // { email, token, demo } 로그인 정보 (token은 서버가 준 로그인 열쇠)
  feature: "",         // 고른 기능: "live" 실시간 통역 · "dub" 영상 더빙 · "" 아직 안 고름 (로그인 뒤 고르기 화면, 12-08)
  dubLang: "en",       // 영상 더빙 목표 언어 (마지막에 고른 것)
  name: "",            // 입력한 이름 그대로
  profile: "",         // 지금 통역에 쓰는 목소리 프로필 (서버 폴더 이름). 비어 있으면 아직 녹음 전
  voice: "",           // 내가 직접 녹음하는 프로필 (다시 녹음은 여기에만 더한다)
  recorded: {},        // { 프로필키: { 감정: 녹음 초, 건너뛰면 -1 } }
  server: "",          // 서버 주소. 비우면 지금 열린 주소를 쓴다
  demo: false,         // 데모 모드: 서버 없이 둘러보기
  sound: true,         // 효과음
  transfer: true,      // 감정·운율 반영
  stream: true,        // 스트리밍 재생
  evaluate: false,     // 평가 지표 계산
  emotion: "",         // 감정 직접 지정 ("" = 자동)
  mode: "sim",         // 통역 방식: "sim" 동시통역(말하는 도중에, /ws/live) · "turn" 문장 단위(말이 끝나면, /ws)
  lang: "en",          // 동시통역 목표 언어: en 영어 · zh 중국어 · ja 일본어 · es 스페인어 · fr 프랑스어 · de 독일어. 문장 단위는 영어만
  learn: false,        // 쓸수록 닮아 가기: 동시통역 중 깨끗한 내 목소리를 서버에 모아 자동 학습 (사용자가 켜야만)
  plain: false,        // 평문 모드 (설정에서 켬): 감정 기능을 끄고 평온 대본만 녹음 · 통역은 동시통역만.
                       // 12-05 엄마 목소리 시험: 감정 녹음까지 쓴 것과 평온만 쓴 것이 귀로도 숫자로도 차이 없음 → 기본은 끔
  demoProfiles: [],    // 데모 모드에서 만든 프로필
  sink: "",            // 통역 소리가 나가는 곳 (오디오 출력 장치 id). "" = 기본. 컴퓨터 크롬·엣지만 (12-08)
  sinkLabel: "",       // 그 장치 이름 (장치 id 가 바뀌면 이름으로 다시 찾음)
};

const clone = (o) => JSON.parse(JSON.stringify(o));

function read() {
  try {
    const raw = localStorage.getItem(KEY);
    return { ...clone(DEFAULTS), ...(raw ? JSON.parse(raw) : {}) };
  } catch {
    return clone(DEFAULTS);
  }
}

export const state = read();
const subs = new Set();

export function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* 저장 불가 환경 */ }
}

export function update(patch) {
  Object.assign(state, patch);
  save();
  subs.forEach((f) => f(state));
}

export function subscribe(f) {
  subs.add(f);
  return () => subs.delete(f);
}

export function reset() {
  try { localStorage.removeItem(KEY); } catch { /* 무시 */ }
  for (const k of Object.keys(state)) delete state[k];
  Object.assign(state, clone(DEFAULTS));
}

// 로그아웃: 계정·이름·목소리만 지우고 서버 주소 같은 기기 설정은 남긴다
export function logout() {
  update({ account: null, name: "", profile: "", voice: "", feature: "" });
}

// 서버(pipeline/profile.py _safe)와 같은 규칙으로 프로필 폴더 이름을 만든다
export function safeName(name) {
  const s = (name || "").normalize("NFC").trim().replace(/[^0-9A-Za-z가-힣_-]/g, "_").slice(0, 40);
  return s || "user";
}

// 서버에 이미 있는 이름과 겹치지 않는 프로필 이름 (이현서 → 이현서_2 → 이현서_3 …)
// 남의 프로필에 내 녹음이 섞이지 않게 한다
export function freeKey(base, taken) {
  if (!taken.has(base)) return base;
  for (let n = 2; ; n++) {
    const k = `${base.slice(0, 36)}_${n}`;
    if (!taken.has(k)) return k;
  }
}
