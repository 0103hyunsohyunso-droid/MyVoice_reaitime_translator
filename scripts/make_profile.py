"""학습한 목소리 모델(models/ft_*.pth)용 웹 앱 프로필 만들기.

  평온(neutral) 스타일 벡터 + 음색 벡터 : 고음질 학습 녹음(data/corpus/<코퍼스>) 중 중간 끊김 없는 문장 약 45초
                                          (eval_synthesis 실험: 끊김 없는 참조 93.6% vs 섞은 참조 89.7%)
  감정(기쁨·슬픔·화남) 벡터 + 운율 기준선 : 기존 등록 녹음(clips) — 실시간 마이크 입력과 같은 조건
  영어 기준 음성(en_baseline)            : 학습한 모델로 다시 합성 (말 속도·음량 보정용)

프로필 벡터는 만들 때 쓴 모델에서만 제대로 동작하므로, 앱도 같은 모델로 실행해야 한다.

실행 (Pod):
  python scripts/make_profile.py --ft models/ft_all.pth --name 이현서_ft --clips profiles/이현서/clips
  MYVOICE_XTTS_FT=models/ft_all.pth bash scripts/run_server.sh     → 화자 프로필에서 '이현서_ft' 선택
"""
import argparse
import json
import shutil
from pathlib import Path

from pipeline import config, profile
from pipeline.corpus import corpus_dir, is_fluent, pick_refs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ft", default=config.XTTS_FT or None, help="파인튜닝 가중치 (.pth). 비우면 기본 XTTS")
    ap.add_argument("--name", required=True, help="새 프로필 이름")
    ap.add_argument("--clips", default=None, help="감정별 등록 녹음 폴더 (<감정>_<번호>.wav). 기본: 프로필에 이미 있는 clips")
    ap.add_argument("--corpus", default="hyunseo", help="data/corpus/<이름> (prep_corpus.py 결과)")
    ap.add_argument("--ref_seconds", type=float, default=45.0, help="평온 목소리 참조 길이")
    ap.add_argument("--refs", choices=["fluent", "mix"], default="fluent",
                    help="fluent = 중간 끊김 없는 문장만 (기본, 더 비슷함) / mix = 길이순으로 섞어서")
    a = ap.parse_args()

    config.XTTS_FT = a.ft or ""   # tts.load() 가 이 가중치를 기본 모델 위에 덮어씀
    refs = pick_refs(corpus_dir(a.corpus), a.ref_seconds, keep=is_fluent if a.refs == "fluent" else None)
    if not refs:
        raise SystemExit(f"참조 음성이 없어요: {corpus_dir(a.corpus)} — 먼저 python scripts/prep_corpus.py")

    dst = profile.profile_dir(a.name) / "clips"
    if a.clips:
        src = Path(a.clips)
        if not src.is_dir():  # 한글 경로가 NFD 로 저장된 경우 대비: 프로필 이름으로 다시 찾기
            src = profile.profile_dir(src.parent.name) / src.name
        if not any(src.glob("*.wav")):
            raise SystemExit(f"등록 녹음(.wav)이 없어요: {a.clips}")
        if src.resolve() != dst.resolve():
            shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"[profile] 모델: {a.ft or '기본 XTTS'} · 평온 참조 {len(refs)}개 · 등록 녹음 {len(list(dst.glob('*.wav')))}개", flush=True)

    meta = profile.build(a.name, neutral_refs=refs)
    en = meta.get("en_baseline") or {}
    print(json.dumps({"name": profile.profile_dir(a.name).name, "emotions": meta["emotions"],
                      "xtts_ft": meta["xtts_ft"], "en_speech_rate": en.get("speech_rate")}, ensure_ascii=False))
    print(f"[save] {profile.profile_dir(a.name)}")


if __name__ == "__main__":
    main()
