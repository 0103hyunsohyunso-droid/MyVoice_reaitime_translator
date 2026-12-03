"""문장 단위 학습 데이터(data/corpus/<이름>/) 읽기 공통 함수.

scripts/prep_corpus.py 가 만들고, finetune_xtts.py · finetune_decoder.py · eval_similarity.py 가 읽는다.
  wavs/A1_003.wav …
  train_ko.csv / train_en.csv / val_ko.csv / val_en.csv   (audio_file|text|speaker_name)
  test.csv                                               (audio_file|text|speaker_name|language, T 블록)
"""
from __future__ import annotations

import csv
from pathlib import Path

from . import config


def corpus_dir(name: str) -> Path:
    return config.CORPUS_DIR / name


def read_meta(path) -> list[dict]:
    """coqui 형식 메타데이터(| 구분) → dict 목록. 파일이 없으면 빈 목록."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="|"))


def pick_refs(corpus: Path, total_s: float = 45.0, langs: tuple = ("ko", "en"), keep=None) -> list[str]:
    """학습용 문장 중 3~8초짜리를 langs 언어로 번갈아(긴 것부터) 골라 XTTS 참조 음성으로 사용.
    keep: 오디오 경로를 받아 True/False 를 돌려주는 추가 조건 (예: 중간에 끊김 없는 문장만)."""
    import soundfile as sf
    pools = {}
    for lg in langs:
        rows = [(r, sf.info(corpus / r["audio_file"]).duration) for r in read_meta(corpus / f"train_{lg}.csv")]
        rows = [x for x in rows if 3 <= x[1] <= 8 and (keep is None or keep(corpus / x[0]["audio_file"]))]
        pools[lg] = sorted(rows, key=lambda x: -x[1])
    out, tot, i = [], 0.0, 0
    while tot < total_s and any(pools.values()):
        lg = langs[i % len(langs)]
        if not pools[lg]:
            lg = next(x for x in langs if pools[x])
        r, d = pools[lg].pop(0)
        out.append(str(corpus / r["audio_file"]))
        tot += d
        i += 1
    return out


def is_fluent(path) -> bool:
    """문장 중간에 0.15초 이상 끊김이 없는 녹음인지 (참조 음성 고르기용).
    실험(scripts/eval_synthesis.py, 2026-11-05): 끊김 없는 참조가 목소리 유사도를 89.7% → 93.6% 로 올림."""
    import soundfile as sf
    from . import prosody
    y, sr = sf.read(path, dtype="float32")
    return prosody.pause_stats(y, sr)[0] == 0
