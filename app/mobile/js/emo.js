// 감정 4가지 (서버 config.EMOTIONS 와 같은 순서)
export const EMOS = ["neutral", "happy", "sad", "angry"];

export const EMO = {
  neutral: { name: "평온", how: "평온하게", color: "blue" },
  happy: { name: "기쁨", how: "기쁘게", color: "yellow" },
  sad: { name: "슬픔", how: "슬프게", color: "purple" },
  angry: { name: "화남", how: "화난 목소리로", color: "red" },
};

export const emoName = (e) => EMO[e]?.name || e || "-";
