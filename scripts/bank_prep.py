"""목소리 은행 준비: 공개 목소리 데이터 → 사람별 폴더 (크기 맞춤 16 kHz WAV) + meta.json.

  python scripts/bank_prep.py zeroth            # (Pod) Hugging Face kresnik/zeroth_korean

출처·라이선스 (CC BY 4.0, 저작자 표시 필요):
  Zeroth-Korean — Lucas Jo, Wonkyum Lee (Atlas Guide / Goodatlas), https://openslr.org/40/
  녹음한 사람들이 공개에 동의한 데이터만 쓴다. 인터넷에 떠도는 목소리를 긁어 오지 않는다.

결과: data/bank/<데이터>/<화자>/<문장>.wav  (한 사람당 최대 MAX_S 초, 신호대잡음 낮은 문장은 뺌)
      data/bank/<데이터>/meta.json  {화자: {seconds, clips, split}}
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config  # noqa: E402
from pipeline import voice_learn as VL  # noqa: E402

BANK = config.ROOT / "data" / "bank"
MAX_S = 420.0          # 한 사람당 7분이면 충분 (은행 학습 5분 + 여유. 시험 사용자는 1분 학습 + 나머지 채점)
SNR_MIN = 15.0

ATTRIBUTION = {
    "zeroth": "Zeroth-Korean corpus (CC BY 4.0) — Lucas Jo and Wonkyum Lee, Atlas Guide / Goodatlas. "
              "https://openslr.org/40/ · Hugging Face mirror kresnik/zeroth_korean. Loudness-normalized and split by speaker.",
}


def zeroth(raw: Path, out: Path) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    snapshot_download("kresnik/zeroth_korean", repo_type="dataset", local_dir=str(raw), allow_patterns=["data/*.parquet"])
    got: dict[str, float] = defaultdict(float)
    meta: dict[str, dict] = {}
    skipped = 0
    for f in sorted((raw / "data").glob("*.parquet")):
        split = "test" if f.name.startswith("test") else "train"
        t = pq.read_table(f, columns=["id", "speaker_id", "audio"])
        for row in t.to_pylist():
            spk = f"zeroth_{row['speaker_id']}"
            if got[spk] >= MAX_S:
                continue
            y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            if VL.quality(y, sr)["snr_db"] < SNR_MIN or len(y) / sr < 1.0:
                skipped += 1
                continue
            d = out / spk
            d.mkdir(parents=True, exist_ok=True)
            sf.write(d / f"{row['id']}.wav", VL.normalize(y, sr), sr)
            got[spk] += len(y) / sr
            m = meta.setdefault(spk, {"seconds": 0.0, "clips": 0, "split": split})
            m["seconds"] = round(got[spk], 1)
            m["clips"] += 1
        print(f"[bank] {f.name}: 지금까지 {len(meta)}명 · {sum(got.values()) / 3600:.1f}시간 · 뺀 문장 {skipped}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["zeroth"])
    ap.add_argument("--raw", default="/root/bank_raw", help="원본 내려받을 곳 (Pod 컨테이너 디스크: 빠르지만 Pod 끄면 지워짐)")
    a = ap.parse_args()
    out = BANK / a.source
    out.mkdir(parents=True, exist_ok=True)
    meta = {"zeroth": zeroth}[a.source](Path(a.raw) / a.source, out)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "ATTRIBUTION.txt").write_text(ATTRIBUTION[a.source] + "\n", encoding="utf-8")
    secs = sorted(m["seconds"] for m in meta.values())
    print(f"[bank] 끝: {len(meta)}명 · 한 사람당 중앙값 {secs[len(secs) // 2]:.0f}초 · 최소 {secs[0]:.0f}초 → {out}", flush=True)


if __name__ == "__main__":
    main()
