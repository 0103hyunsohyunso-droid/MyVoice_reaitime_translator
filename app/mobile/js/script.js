// 1차 녹음 대본: 웹 앱과 똑같이 서버 대본(pipeline/profile.py 의 ENROLL_SCRIPT)을 /api/script 로 받아 와서 쓴다.
// 대본을 바꾸고 싶으면 서버 쪽 ENROLL_SCRIPT 를 고치면 앱과 웹 앱이 함께 바뀐다.
// (서버는 "그 대본을 읽었다"고 보고 말 속도를 계산하므로 대본은 서버 한 곳에서만 관리한다)
import { EMOS, EMO } from "./emo.js";

// 서버에 연결되기 전·데모 모드에서 보여 줄 복사본 (서버 ENROLL_SCRIPT 와 같은 내용)
export const FALLBACK_SCRIPT = {
  neutral: {
    label: "평온하게 (진지한 어조)",
    text: "안녕하세요. 지금부터 제 목소리를 사전 등록하도록 하겠습니다. 이렇게 대본을 읽으며 등록을 마치면, 제 목소리와 감정이 담겨서 다른 언어로 나온다고 합니다. 오늘 회의는 오후 세 시에 시작하고, 자료는 미리 메일로 보내 드리겠습니다.",
  },
  happy: {
    label: "기쁘게 (밝고 신난 어조)",
    text: "아! 이렇게 되면 해외 교수님과의 미팅에서도 기계음이 아닌, 제 목소리가 그대로 나오겠네요! 이 기술 정말 신기한데요? 하하하! 너무 기대돼요! 오늘 정말 좋은 소식을 들었어요!",
  },
  sad: {
    label: "슬프게 (힘없고 느린 어조)",
    text: "아쉽게도 이번에는 함께하지 못하게 되었어요. 오랫동안 준비했는데 결과가 좋지 않아서 마음이 무겁네요. 그래도 다음에는 꼭 다시 만날 수 있으면 좋겠어요.",
  },
  angry: {
    label: "화난 어조 (단호하고 강하게)",
    text: "이건 정말 말이 안 됩니다. 몇 번이나 말씀드렸는데 왜 아직도 그대로인가요? 지금 당장 확인해 주세요. 더 이상은 기다릴 수 없습니다.",
  },
};

// 평문 모드의 두 번째 평온 대본 (감정이 실리지 않는 일상 문장). 서버에는 평온 녹음으로 저장된다.
// 평온 녹음이 길수록 동시통역 목소리의 참조·조절 목표가 넉넉해진다 (참조는 최대 25초).
export const PLAIN_EXTRA = "오늘은 날씨가 맑고 바람이 조금 불어요. 아침에 커피를 한 잔 마시고, 오전에는 밀린 메일에 답장을 했습니다. " +
  "점심을 먹은 뒤에는 다음 주 일정을 정리했고, 저녁에는 가족과 함께 동네를 천천히 걸을 생각입니다.";

// 녹음 단계: 감정마다 한 번. 평온은 감정 판단의 기준선이라 꼭 필요하고, 나머지는 건너뛸 수 있다.
// plain(평문 모드): 감정 대본 없이 평온 대본 두 개 (두 번째는 건너뛸 수 있음)
export function recordSteps(script, plain = false) {
  const s = script && script.neutral ? script : FALLBACK_SCRIPT;
  if (plain) {
    const guide = "평소에 말하듯 편하게 · 10~20초면 충분해요";
    return [
      { id: "neutral", emotion: "neutral", required: true, title: "평소 말투로 읽어 주세요", guide, text: s.neutral.text },
      { id: "neutral2", emotion: "neutral", required: false, title: "한 번 더, 평소 말투로 읽어 주세요",
        guide: "녹음이 길수록 더 닮아요 · 건너뛰어도 돼요", text: PLAIN_EXTRA },
    ];
  }
  return EMOS.filter((e) => s[e]?.text).map((e) => {
    const tone = ((s[e].label || "").match(/\((.+)\)/) || [])[1] || "";
    return {
      id: e,
      emotion: e,
      required: e === "neutral",
      title: `${EMO[e].how} 읽어 주세요`,
      guide: `${tone ? tone + " · " : ""}10~20초면 충분해요`,
      text: s[e].text,
    };
  });
}

// 위쪽 진행 막대: 로그인 · 이름 · 녹음(steps개) 중 몇 단계를 마쳤는지 (%)
export const flowPct = (done, steps = EMOS.length) => Math.min(100, (done / (steps + 2)) * 100);
