// 효과음: 소리 파일 없이 브라우저(Web Audio)에서 직접 만든다.
// 다른 앱의 소리를 가져오지 않으니 저작권 걱정이 없고, 앱 용량도 늘지 않는다.
import { state } from "./store.js";

let ac = null;

function audio() {
  if (!ac) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    ac = new AC();
  }
  if (ac.state === "suspended") ac.resume();
  return ac;
}

// 음 하나: 주파수 f(Hz)를 at초 뒤에 len초 동안. 맑은 소리는 2배음을 살짝 섞는다.
function note(a, f, at, len, { type = "sine", vol = 0.16, bend = 1, bright = 0.25 } = {}) {
  const t = a.currentTime + at;
  const g = a.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vol, t + 0.008);
  g.gain.exponentialRampToValueAtTime(0.0001, t + len);
  g.connect(a.destination);
  const parts = bright ? [[f, 1], [f * 2, bright]] : [[f, 1]];
  for (const [freq, k] of parts) {
    const o = a.createOscillator();
    const og = a.createGain();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    if (bend !== 1) o.frequency.exponentialRampToValueAtTime(freq * bend, t + len);
    og.gain.value = k;
    o.connect(og).connect(g);
    o.start(t);
    o.stop(t + len + 0.05);
  }
}

const SOUNDS = {
  // 맞았어요: 위로 올라가는 두 음 "띵-딩"
  correct: (a) => { note(a, 1046.5, 0, 0.16); note(a, 1568, 0.1, 0.42); },
  // 틀렸어요: 낮게 내려가는 두 음
  wrong: (a) => {
    note(a, 233, 0, 0.18, { type: "triangle", vol: 0.14, bright: 0 });
    note(a, 175, 0.13, 0.32, { type: "triangle", vol: 0.14, bright: 0 });
  },
  // 다음으로 넘어가기: 짧은 "뽁"
  next: (a) => note(a, 784, 0, 0.12, { bend: 1.35, vol: 0.12 }),
  // 녹음 시작 / 끝
  recStart: (a) => { note(a, 659, 0, 0.1, { vol: 0.12 }); note(a, 988, 0.08, 0.16, { vol: 0.12 }); },
  recStop: (a) => { note(a, 988, 0, 0.1, { vol: 0.12 }); note(a, 659, 0.08, 0.16, { vol: 0.12 }); },
  // 다 끝났어요: 도-미-솔-도 팡파르
  complete: (a) => {
    [523.25, 659.25, 783.99].forEach((f, i) => note(a, f, i * 0.11, 0.2, { vol: 0.14 }));
    note(a, 1046.5, 0.33, 0.7, { vol: 0.16 });
    note(a, 1318.5, 0.33, 0.7, { vol: 0.08, bright: 0 });
  },
};

export function sfx(name) {
  if (!state.sound) return;
  try {
    const a = audio();
    if (a) SOUNDS[name]?.(a);
  } catch { /* 소리가 안 나도 앱은 계속 */ }
  // 안드로이드만 진동 (아이폰 사파리는 지원 안 함). 화면을 한 번도 안 눌렀으면 브라우저가 막는다
  if (name === "wrong" && navigator.userActivation?.hasBeenActive) navigator.vibrate?.(60);
}
