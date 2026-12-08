// 앱 아이콘 (SVG). 글자색(currentColor)을 따라가고, 감정 얼굴만 흰색.
const S = (body, vb = "0 0 24 24") => `<svg class="ico" viewBox="${vb}" aria-hidden="true">${body}</svg>`;
const stroke = (d, w = 2.6) => `<path d="${d}" fill="none" stroke="currentColor" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`;
const face = (mouth, extra = "") =>
  S(`<circle cx="12" cy="12" r="9" fill="none" stroke="#fff" stroke-width="2.4"/>
     <circle cx="9" cy="10" r="1.5" fill="#fff"/><circle cx="15" cy="10" r="1.5" fill="#fff"/>
     <path d="${mouth}" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/>${extra}`);

const ICONS = {
  mic: S(`<rect x="8" y="2.5" width="8" height="12.5" rx="4" fill="currentColor"/>${stroke("M5 11.5a7 7 0 0 0 14 0M12 18.5v3", 2.4)}`),
  stop: S(`<rect x="6" y="6" width="12" height="12" rx="3" fill="currentColor"/>`),
  pip: S(`<rect x="2.5" y="4.5" width="19" height="15" rx="2.6" fill="none" stroke="currentColor" stroke-width="2.2"/><rect x="11.5" y="11" width="7.5" height="6" rx="1.3" fill="currentColor"/>`),
  speaker: S(`<path d="M4 9.2h3.6L12 5.4v13.2l-4.4-3.8H4a1 1 0 0 1-1-1V10.2a1 1 0 0 1 1-1z" fill="currentColor"/>${stroke("M15.6 8.6a4.8 4.8 0 0 1 0 6.8M18.2 6a8.4 8.4 0 0 1 0 12", 2.2)}`),
  close: S(stroke("M6 6l12 12M18 6 6 18", 3)),
  check: S(stroke("M5 12.5l4.5 4.5L19 7.5", 3.2)),
  chevDown: S(stroke("M6 9.5l6 6 6-6", 2.8)),
  refresh: S(stroke("M19.5 12a7.5 7.5 0 1 1-2.2-5.3M19.5 4.5v4h-4", 2.6)),
  headphones: S(`${stroke("M4 15v-3a8 8 0 0 1 16 0v3", 2.4)}<rect x="3" y="13.5" width="5" height="7" rx="2" fill="currentColor"/><rect x="16" y="13.5" width="5" height="7" rx="2" fill="currentColor"/>`),
  back: S(stroke("M15 5l-7 7 7 7", 3)),
  play: S(`<path d="M8 5.2v13.6a1 1 0 0 0 1.5.9l10.6-6.8a1 1 0 0 0 0-1.7L9.5 4.3A1 1 0 0 0 8 5.2z" fill="currentColor"/>`),
  gear: S(`<path fill-rule="evenodd" d="M12 2.5l1.7 2.3 2.8-.6.6 2.8 2.6 1.3-1 2.7 1 2.7-2.6 1.3-.6 2.8-2.8-.6L12 21.5l-1.7-2.3-2.8.6-.6-2.8-2.6-1.3 1-2.7-1-2.7 2.6-1.3.6-2.8 2.8.6zM15.4 12a3.4 3.4 0 1 1-6.8 0 3.4 3.4 0 0 1 6.8 0z" fill="currentColor"/>`),
  wave: S(stroke("M4 10.5v3M8 7v10M12 4v16M16 7.5v9M20 10.5v3", 2.8)),
  plug: S(`${stroke("M9 3v4M15 3v4M12 17v4", 2.6)}<path d="M6 7h12v4a6 6 0 0 1-12 0z" fill="currentColor"/>`),
  timer: S(`${stroke("M12 13V9.5M9.5 2.5h5", 2.4)}<circle cx="12" cy="13.5" r="7.5" fill="none" stroke="currentColor" stroke-width="2.4"/>`),

  // 감정 얼굴 (흰색, 색 있는 동그라미 위에 올림)
  face_neutral: face("M8.5 15.2h7"),
  face_happy: face("M8 14q4 4.2 8 0"),
  face_sad: face("M8 16.6q4-3.6 8 0"),
  face_angry: face("M8.5 16h7", `<path d="M7 7.2l3.3 1.4M17 7.2l-3.3 1.4" stroke="#fff" stroke-width="2" stroke-linecap="round"/>`),
};

export const icon = (name) => ICONS[name] || "";
