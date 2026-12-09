"""(Pod) 영상 하나 더빙: 나오는 사람마다 그 사람 목소리 그대로 다른 언어로, 배경음은 그대로 (pipeline/dub.py).

  python scripts/dub_video.py --video /root/work/in/clip.mp4 [--lang en] [--out /root/work/dub/clip] [--bank 드라마이름]
  → <out>/dubbed.mp4 · index.html (들어 보기) · lines.json (문장마다 시각 · 사람 · 받아쓰기 · 통역 · 빠르기)
    · lines/*.wav · speakers/spk*_ref.wav · spk*_track.wav (그 사람 대사만) · spk*_dub.wav (그 사람 더빙만)

허락 받은 영상만 쓰고, 결과(목소리 소리)는 공개 · 저장소에 올리지 않는다. 결과는 Pod 의 컨테이너 디스크(/root/work)에 두면
Pod 을 끄면 사라지므로 필요한 것만 Mac 으로 옮긴다. Gemini 키는 환경변수 GEMINI_API_KEY (ssh 입력으로 넘김)."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--lang", default="en", help="en zh ja es fr de")
    ap.add_argument("--out")
    ap.add_argument("--no-tune", action="store_true", help="목소리 맞추기를 건너뜀 (빠르지만 덜 닮음)")
    ap.add_argument("--bank", help="배우 목록 이름 (pipeline/actor_bank): 같은 드라마 여러 장면에서 같은 배우 목소리를 계속 씀")
    a = ap.parse_args()
    from pipeline import dub, dub_page
    v = Path(a.video)
    out = Path(a.out or f"/root/work/dub/{v.stem}_{a.lang}")
    out.mkdir(parents=True, exist_ok=True)
    if v.suffix.lower() == ".mp4" and v.resolve() != (out / "orig.mp4").resolve():
        shutil.copy(v, out / "orig.mp4")                 # 들어 보기 페이지에서 원래 영상과 나란히
    r = dub.run(v, out, target=a.lang, tune=not a.no_tune, bank=a.bank)
    for L in r["lines"]:
        print(f"{L['start']:6.1f}s 사람 {L['spk']} | {L['text'][:40]} → {L.get('tr', '')[:70]} ({L.get('rate', 1)}배)")
    print("들어 보기:", dub_page.write(out))


if __name__ == "__main__":
    main()
