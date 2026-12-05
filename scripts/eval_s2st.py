"""음성→음성 번역 방식 비교표 만들기 (v2 실험 공통 채점기).

각 방식의 출력 폴더(<root>/<방식>/T1_00x.wav + timings.json)를 같은 기준으로 채점한다.
기준과 지표 설명은 pipeline/s2st_eval.py 맨 위 참고.

실행 예:
  python scripts/eval_s2st.py                         # out/s2st/ 아래 모든 방식
  python scripts/eval_s2st.py --systems gemini_live v1 # 일부만
  python scripts/eval_s2st.py --no-wavlm               # ECAPA만 (빠름)

결과: <root>/summary.json, <root>/summary.md (보고서에 붙일 표)
GPU 없이 Mac에서도 돈다 (ECAPA·WavLM은 작아서 CPU로 충분).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline import config
from pipeline import s2st_eval as S
from pipeline.speaker_verify import verifiers

LABEL = {
    "v1": "v1 지금 (Whisper→Gemini→XTTS 파인튜닝)",
    "a_qwen": "A 빠른 캐스케이드 (Qwen3-TTS)",
    "gemini_live": "Gemini Live Translate 그대로",
    "b_gemini_vc": "B Gemini + 내 목소리 변환",
    "a_qwen_zs": "A 빠른 캐스케이드 (Qwen3-TTS 제로샷)",
    "b_gemini_live_seedvc": "B 오프라인 (Gemini 영어를 다 받은 뒤 변환, 지연은 계산값)",
    "b_live_real": "B 실시간 실측 (Mac→Pod→Gemini→조각 변환→Mac)",
}


def fmt(v, unit=""):
    return "—" if v is None else f"{v:g}{unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(config.ROOT / "out" / "s2st"))
    ap.add_argument("--systems", nargs="*", help="채점할 방식 폴더 이름 (기본: root 아래 전부)")
    ap.add_argument("--real_dir", default=str(config.ROOT / "eval_real"), help="실제 내 T 녹음 20개")
    ap.add_argument("--anchors", default=str(config.ROOT / "eval_sim3" / "results.json"))
    ap.add_argument("--no-wavlm", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    names = a.systems or sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("T1_*.wav")))
    if not names:
        raise SystemExit(f"{root} 아래에 채점할 방식 폴더가 없어요")

    vs = verifiers()
    if a.no_wavlm:
        vs.pop("wavlm", None)
    anchors = S.load_anchors(Path(a.anchors))
    cen = S.real_centroid(Path(a.real_dir), vs)
    items = S.ko_items()

    res = {}
    for n in names:
        res[n] = S.score_system(root / n, cen, anchors, vs, items)
        print(n, json.dumps(res[n]["summary"], ensure_ascii=False), flush=True)

    main_v = "ecapa" if "ecapa" in vs else next(iter(vs))
    lines = [
        f"| 방식 | 목소리 유사도 ({main_v.upper()}) | 말 끝 → 첫 소리 | 말 시작 → 첫 소리 | 번역 chrF | 문장 수 |",
        "|---|---|---|---|---|---|",
    ]
    for n in names:
        s = res[n]["summary"]
        lines.append(f"| {LABEL.get(n, n)} | {fmt(s.get(f'{main_v}_norm_mean'), '%')} | "
                     f"{fmt(s['lag_end_ms_median'], ' ms')} | {fmt(s['lag_start_ms_median'], ' ms')} | "
                     f"{fmt(s['chrf_mean'])} | {s['n']} |")
    lines += [
        "",
        "- 목소리 유사도: 0% = XTTS 내장 화자 중 나와 가장 비슷한 남, 100% = 실제 내 영어 녹음 (포스터와 같은 기준).",
        "  참고로 포스터의 v1 TTS만 잰 값은 영어 92.9% (eval_sim3, ft_all).",
        "- 지연은 중앙값. '말 끝 → 첫 소리'가 음수면 내가 말하는 도중에 영어가 이미 시작된 것 (동시통역).",
        "- chrF는 T 블록 영어 문장과 비교한 참고값 (정답 번역이 하나가 아니라서 절대 기준은 아님).",
    ]
    md = "\n".join(lines)
    print("\n" + md)
    (root / "summary.md").write_text(md + "\n", encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n저장:", root / "summary.md")


if __name__ == "__main__":
    main()
