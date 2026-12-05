"""다양한 공개 목소리 받기 (Pod): 영어·감정·나이 다양한 데이터 → data/bank/<데이터>/<화자>/<문장>.flac + meta.json + clips.csv.

  python scripts/bank_fetch.py vctk libritts_r globe cremad ravdess ears expresso   # 순서대로, 원본은 하나 끝날 때마다 지움
  python scripts/bank_fetch.py summary                                              # data/bank/index.json (전체 표)

원칙 (2026-12-05 사용자와 정함)
  · 만든 사람이 라이선스를 붙여 공개한 데이터만. 인터넷에서 긁어 온 목소리(YouTube 등)는 안 씀.
  · 받기 전에 사용자에게 출처·크기·라이선스를 알리고 허락받은 것만 여기 넣는다.
  · 원본 소리는 그대로 두고 모노 + 최대 24 kHz 로만 줄여 FLAC 저장 (크기 맞춤은 쓸 때. 감정 데이터는 큰 소리·작은 소리도 정보라서).
    신호대잡음(snr_db)은 clips.csv 에 적어 두고, 거르는 건 쓰는 쪽에서.
  · 비상업(NC) 라이선스가 섞여 있다: 학교 과제·연구에는 되지만, 상업화하면 EARS·Expresso·RAVDESS 는 빼야 함.

데이터 (출처 · 라이선스 · 받는 양)
  vctk        CSTR VCTK 0.92, Univ. of Edinburgh · CC BY 4.0 · 110명 전부 (mic1)
  libritts_r  LibriTTS-R, Google (OpenSLR 141; HF 사본 mythicinfinity/libritts_r) · CC BY 4.0 · dev/test clean·other 4묶음
  globe       GLOBE (Common Voice 정제), HF MushanW/GLOBE · CC0 · test + val + train 10묶음
  cremad      CREMA-D, Cao et al. · ODbL 1.0 + DbCL 1.0 · 91명 전부
  ravdess     RAVDESS, Livingstone & Russo (Zenodo 1188976) · CC BY-NC-SA 4.0 · 말하기 소리 24명
  ears        EARS, Meta (facebookresearch/ears_dataset) · CC BY-NC 4.0 · 나이·성별 고르게 30명
  expresso    Expresso 낭독 부분, Meta · CC BY-NC 4.0 · HF ylacombe/expresso
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config  # noqa: E402

BANK = config.ROOT / "data" / "bank"
SR_MAX = 24000
WORKERS = int(os.getenv("BANK_WORKERS", "24"))

ATTRIBUTION = {
    "vctk": "CSTR VCTK Corpus 0.92 (CC BY 4.0) — Junichi Yamagishi, Christophe Veaux, Kirsten MacDonald, "
            "Centre for Speech Technology Research, University of Edinburgh. https://doi.org/10.7488/ds/2645",
    "libritts_r": "LibriTTS-R (CC BY 4.0) — Koizumi et al., Google. https://www.openslr.org/141/ "
                  "(derived from LibriTTS / LibriSpeech, LibriVox public-domain audiobooks). "
                  "Downloaded from the Hugging Face copy mythicinfinity/libritts_r; speaker sex from LibriSpeech SPEAKERS.TXT (OpenSLR 12).",
    "globe": "GLOBE (CC0 1.0) — Wang et al., https://huggingface.co/datasets/MushanW/GLOBE (filtered and enhanced Mozilla Common Voice)",
    "cremad": "CREMA-D (Open Database License 1.0 + Database Contents License 1.0) — Cao, Cooper, Keutmann, Gur, Nenkova, Verma. "
              "https://github.com/CheyneyComputerScience/CREMA-D",
    "ravdess": "RAVDESS (CC BY-NC-SA 4.0) — Livingstone & Russo (2018), PLoS ONE 13(5): e0196391. https://zenodo.org/records/1188976",
    "ears": "EARS: Expressive Anechoic Recordings of Speech (CC BY-NC 4.0) — Richter et al., Meta. "
            "https://github.com/facebookresearch/ears_dataset",
    "expresso": "Expresso, read-speech portion (CC BY-NC 4.0) — Nguyen et al., Meta. https://speechbot.github.io/expresso/ "
                "· Hugging Face copy ylacombe/expresso",
}
LICENSE = {"vctk": "CC BY 4.0", "libritts_r": "CC BY 4.0", "globe": "CC0 1.0", "cremad": "ODbL 1.0 + DbCL 1.0",
           "ravdess": "CC BY-NC-SA 4.0", "ears": "CC BY-NC 4.0", "expresso": "CC BY-NC 4.0"}


# ---------------- 공통: 소리 한 개 저장 (프로세스 여러 개) ----------------
def _snr_db(y: np.ndarray, sr: int) -> float:
    n = int(0.02 * sr)
    if len(y) < 4 * n:
        return 0.0
    fr = y[: len(y) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-10)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def _put(job: tuple) -> tuple:
    """(원본 경로 또는 bytes, 저장 경로) → (저장 경로, 초, snr) / 실패하면 (저장 경로, None, 오류)."""
    src, dst = job
    try:
        import soxr
        y, sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, dtype="float32", always_2d=True)
        y = y.mean(1)
        if sr > SR_MAX:
            y, sr = soxr.resample(y, sr, SR_MAX, quality="HQ"), SR_MAX
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, np.clip(y, -1, 1), sr, format="FLAC", subtype="PCM_16")
        return dst, round(len(y) / sr, 3), round(_snr_db(y, sr), 1)
    except Exception as e:
        return dst, None, repr(e)[:200]


class Bank:
    """데이터 하나: 저장 + meta.json(화자별) + clips.csv(문장별)."""

    COLS = ["file", "speaker", "seconds", "snr_db", "emotion", "intensity", "style", "text", "split"]

    def __init__(self, name: str):
        self.name, self.out = name, BANK / name
        self.out.mkdir(parents=True, exist_ok=True)
        self.spk: dict[str, dict] = {}
        self.rows: list[dict] = []
        self.pending: list[tuple] = []
        self.failed = 0
        self.pool = ProcessPoolExecutor(WORKERS)

    def speaker(self, spk: str, **info) -> None:
        s = self.spk.setdefault(spk, {"gender": None, "age": None, "accent": None, "lang": None, "seconds": 0.0, "clips": 0,
                                       "emotions": {}})
        for k, v in info.items():
            if v not in (None, "") and s.get(k) in (None, ""):
                s[k] = v

    def add(self, spk: str, clip: str, src, **row) -> None:
        dst = str(self.out / spk / f"{clip}.flac")
        self.pending.append(((src, dst), {"speaker": spk, **row}))
        if len(self.pending) >= 2000:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        jobs, rows = zip(*self.pending)
        self.pending = []
        for (dst, sec, snr), row in zip(self.pool.map(_put, jobs, chunksize=16), rows):
            if sec is None:
                self.failed += 1
                if self.failed <= 5:
                    print(f"[bank] {self.name} 실패 {dst}: {snr}", flush=True)
                continue
            s = self.spk[row["speaker"]]
            s["seconds"] = round(s["seconds"] + sec, 1)
            s["clips"] += 1
            if row.get("emotion"):
                s["emotions"][row["emotion"]] = s["emotions"].get(row["emotion"], 0) + 1
            self.rows.append({"file": str(Path(dst).relative_to(self.out)), "seconds": sec, "snr_db": snr, **row})
        print(f"[bank] {self.name}: 지금까지 {len(self.spk)}명 · {len(self.rows)}개 · "
              f"{sum(r['seconds'] for r in self.rows) / 3600:.1f}시간 · 실패 {self.failed}", flush=True)

    def close(self) -> dict:
        self.flush()
        self.pool.shutdown()
        self.spk = {k: v for k, v in self.spk.items() if v["clips"]}
        (self.out / "meta.json").write_text(json.dumps(self.spk, ensure_ascii=False, indent=1), encoding="utf-8")
        with open(self.out / "clips.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, self.COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)
        (self.out / "ATTRIBUTION.txt").write_text(ATTRIBUTION[self.name] + "\nLicense: " + LICENSE[self.name] + "\n", encoding="utf-8")
        h = sum(r["seconds"] for r in self.rows) / 3600
        print(f"[bank] {self.name} 끝: {len(self.spk)}명 · {len(self.rows)}개 · {h:.1f}시간 · 실패 {self.failed}", flush=True)
        return {"speakers": len(self.spk), "clips": len(self.rows), "hours": round(h, 2)}


def _get(url: str, dst: Path) -> Path:
    """이어받기 되는 내려받기 (curl). 이미 다 받았으면 건너뜀."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.with_suffix(dst.suffix + ".done").exists():
        return dst
    t = time.time()
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-C", "-", "-o", str(dst), url], check=True)
    dst.with_suffix(dst.suffix + ".done").touch()
    print(f"[bank] 받음 {dst.name} {dst.stat().st_size / 1e9:.2f} GB · {time.time() - t:.0f}초", flush=True)
    return dst


def _gender(g) -> str | None:
    g = (g or "").strip().lower()
    return {"m": "male", "male": "male", "f": "female", "female": "female", "male_masculine": "male",
            "female_feminine": "female"}.get(g, g or None)


# ---------------- 데이터별 ----------------
def vctk(raw: Path) -> dict:
    z = _get("https://datashare.ed.ac.uk/download/DS_10283_3443.zip", raw / "DS_10283_3443.zip")
    with zipfile.ZipFile(z) as outer:
        names = outer.namelist()
        print("[bank] vctk 바깥 zip:", names, flush=True)
        for n in names:
            if "license" in n.lower():
                print("[bank] vctk 라이선스 파일 앞부분:", outer.read(n)[:300].decode("utf-8", "replace").replace("\n", " "), flush=True)
        inner = next(n for n in names if n.lower().endswith(".zip"))
        outer.extract(inner, raw)
    z.unlink()                                       # 바깥 zip 은 이제 필요 없음 (디스크 아끼기)
    b = Bank("vctk")
    with zipfile.ZipFile(raw / inner) as zf:
        info = next(n for n in zf.namelist() if n.endswith("speaker-info.txt"))
        for line in zf.read(info).decode("utf-8", "replace").splitlines()[1:]:
            f = line.split()
            if len(f) >= 3 and re.match(r"^[ps]\d+$", f[0]):
                b.speaker(f"vctk_{f[0]}", age=f[1], gender=_gender(f[2]), accent=f[3] if len(f) > 3 else None, lang="en")
        txt = {Path(n).stem: zf.read(n).decode("utf-8", "replace").strip() for n in zf.namelist() if n.endswith(".txt") and (n.startswith("txt/") or "/txt/" in n)}
        wavs = [n for n in zf.namelist() if n.endswith("_mic1.flac")]
        zf.extractall(raw / "x", members=wavs)
    (raw / inner).unlink()
    for n in sorted(wavs):
        stem = Path(n).stem.replace("_mic1", "")
        spk = f"vctk_{stem.split('_')[0]}"
        b.speaker(spk, lang="en")
        b.add(spk, stem, str(raw / "x" / n), text=txt.get(stem))
    return b.close()


def libritts_r(raw: Path) -> dict:
    """OpenSLR 미러가 너무 느려서(12-05 실측 0.3~1.4 MB/s) 같은 데이터의 Hugging Face 사본(mythicinfinity/libritts_r, CC BY 4.0)에서.
    성별은 LibriSpeech 화자 목록(OpenSLR 12 raw-metadata, 같은 화자 번호)에서."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    meta = _get("https://www.openslr.org/resources/12/raw-metadata.tar.gz", raw / "raw-metadata.tar.gz")
    subprocess.run(["tar", "xzf", str(meta), "--no-same-owner", "-C", str(raw)], check=True)
    gender = {}
    for p in raw.rglob("SPEAKERS.TXT"):                 # "ID | SEX | SUBSET | MINUTES | NAME"
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            f = [x.strip() for x in line.split("|")]
            if not line.startswith(";") and len(f) >= 2 and f[0].isdigit():
                gender[f[0]] = _gender(f[1])
    print(f"[bank] libritts_r 성별 정보 {len(gender)}명", flush=True)
    files = sorted(f for f in HfApi().list_repo_files("mythicinfinity/libritts_r", repo_type="dataset")
                   if f.endswith(".parquet") and Path(f).parent.name in ("dev.clean", "dev.other", "test.clean", "test.other"))
    b = Bank("libritts_r")
    for f in files:
        p = Path(hf_hub_download("mythicinfinity/libritts_r", f, repo_type="dataset", local_dir=str(raw)))
        split = Path(f).parent.name
        for batch in pq.ParquetFile(p).iter_batches(batch_size=500):
            for r in batch.to_pylist():
                sid = str(r["speaker_id"])
                spk = f"libritts_{sid}"
                b.speaker(spk, gender=gender.get(sid), lang="en")
                b.add(spk, r.get("id") or Path(r["path"]).stem, r["audio"]["bytes"], text=r.get("text_normalized"), split=split)
        p.unlink()
    return b.close()


def globe(raw: Path) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files("MushanW/GLOBE", repo_type="dataset") if f.endswith(".parquet")]
    train = sorted(f for f in files if "/train-" in f)[:10]
    pick = sorted(f for f in files if "/test-" in f or "/val-" in f) + train
    b = Bank("globe")
    for f in pick:
        p = Path(hf_hub_download("MushanW/GLOBE", f, repo_type="dataset", local_dir=str(raw)))
        split = Path(f).name.split("-")[0]
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=500):
            for i, r in enumerate(batch.to_pylist()):
                spk = f"globe_{r['speaker_id']}"
                b.speaker(spk, gender=_gender(r.get("gender")), age=r.get("age") or None, accent=r.get("accent") or None, lang="en")
                clip = Path(r["audio"].get("path") or f"{split}_{len(b.rows) + len(b.pending)}").stem
                b.add(spk, clip, r["audio"]["bytes"], text=r.get("transcript"), split=split)
        p.unlink()
        print(f"[bank] globe {f} 끝", flush=True)
    return b.close()


def cremad(raw: Path) -> dict:
    import urllib.request
    repo = "CheyneyComputerScience/CREMA-D"
    tree = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{repo}/git/trees/master?recursive=1"))
    wavs = sorted(t["path"] for t in tree["tree"] if t["path"].startswith("AudioWAV/") and t["path"].endswith(".wav"))
    print(f"[bank] cremad 소리 {len(wavs)}개 (truncated={tree.get('truncated')})", flush=True)
    demo = urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/master/VideoDemographics.csv").read().decode()
    lic = urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/master/LICENSE.txt").read().decode()
    print("[bank] cremad 라이선스:", lic.strip().replace("\n", " ")[:200], flush=True)

    def dl(path):
        dst = raw / path
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            for k in range(5):
                try:
                    urllib.request.urlretrieve(f"https://media.githubusercontent.com/media/{repo}/master/{path}", dst)
                    break
                except Exception:
                    time.sleep(2 * (k + 1))
        return dst

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(dl, wavs))
    b = Bank("cremad")
    for row in csv.DictReader(io.StringIO(demo)):
        b.speaker(f"cremad_{row['ActorID']}", age=row.get("Age"), gender=_gender(row.get("Sex")), accent=row.get("Race"), lang="en")
    emo = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
    inten = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}
    for p in wavs:
        f = raw / p
        if not f.exists() or f.stat().st_size < 1000:      # LFS 한도 초과 등으로 못 받은 파일
            continue
        actor, sent, e, i = Path(p).stem.split("_")
        b.speaker(f"cremad_{actor}", lang="en")
        b.add(f"cremad_{actor}", Path(p).stem, str(f), emotion=emo.get(e, e), intensity=inten.get(i, i), style=sent)
    return b.close()


def ravdess(raw: Path) -> dict:
    z = _get("https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1", raw / "Audio_Speech_Actors_01-24.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(raw / "x")
    emo = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fear", "07": "disgust", "08": "surprise"}
    text = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}
    b = Bank("ravdess")
    for w in sorted((raw / "x").rglob("*.wav")):
        f = w.stem.split("-")
        if len(f) != 7:
            continue
        spk = f"ravdess_{f[6]}"
        b.speaker(spk, gender="male" if int(f[6]) % 2 else "female", lang="en")
        b.add(spk, w.stem, str(w), emotion=emo.get(f[2]), intensity="normal" if f[3] == "01" else "strong", text=text.get(f[4]))
    return b.close()


def ears(raw: Path, n_spk: int = 30) -> dict:
    import urllib.request
    stats = json.load(urllib.request.urlopen("https://raw.githubusercontent.com/facebookresearch/ears_dataset/main/speaker_statistics.json"))
    cells = defaultdict(list)                       # (나이대, 성별) 칸마다 돌아가며 뽑기 → 나이·성별 고르게
    for spk, s in sorted(stats.items()):
        cells[(s.get("age"), s.get("gender"))].append(spk)
    pick = []
    while len(pick) < n_spk and any(cells.values()):
        for k in sorted(cells, key=str):
            if cells[k] and len(pick) < n_spk:
                pick.append(cells[k].pop(0))
    print("[bank] ears 고른 화자:", Counter((stats[p]["age"], stats[p]["gender"]) for p in pick), flush=True)
    b = Bank("ears")
    for spk in sorted(pick):
        s = stats[spk]
        b.speaker(f"ears_{spk}", age=s.get("age"), gender=_gender(s.get("gender")), accent=s.get("native language"), lang="en")
        z = _get(f"https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{spk}.zip", raw / f"{spk}.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw / "x")
        for w in sorted((raw / "x").rglob("*.wav")):
            m = re.match(r"emo_([a-z]+)_", w.stem)
            b.add(f"ears_{spk}", w.stem, str(w), emotion=m.group(1) if m else None, style=w.stem.split("_")[0])
        b.flush()
        shutil.rmtree(raw / "x", ignore_errors=True)        # 사람마다 원본 지움 (디스크 아끼기)
        z.unlink()
    return b.close()


def expresso(raw: Path) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files("ylacombe/expresso", repo_type="dataset") if f.endswith(".parquet"))
    b = Bank("expresso")
    for f in files:
        p = Path(hf_hub_download("ylacombe/expresso", f, repo_type="dataset", local_dir=str(raw)))
        for batch in pq.ParquetFile(p).iter_batches(batch_size=200):
            for r in batch.to_pylist():
                spk = f"expresso_{r['speaker_id']}"
                b.speaker(spk, lang="en")
                style = r.get("style")
                emo = style if style in ("happy", "sad", "confused", "laughing", "whisper", "default") else None
                b.add(spk, r.get("id") or Path(r["audio"].get("path") or "x").stem, r["audio"]["bytes"],
                      emotion=emo, style=style, text=r.get("text"))
        p.unlink()
    return b.close()


SOURCES = {"vctk": vctk, "libritts_r": libritts_r, "globe": globe, "cremad": cremad, "ravdess": ravdess,
           "ears": ears, "expresso": expresso}


def summary() -> dict:
    """data/bank 아래 전부: 데이터별 사람 수 · 시간 · 성별 · 나이 · 감정."""
    out = {}
    for d in sorted(p for p in BANK.iterdir() if (p / "meta.json").exists()):
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        emo = Counter()
        for s in m.values():
            emo.update(s.get("emotions") or {})
        out[d.name] = {"speakers": len(m), "hours": round(sum(s.get("seconds", 0) for s in m.values()) / 3600, 2),
                       "gender": dict(Counter(s.get("gender") or "?" for s in m.values())),
                       "age": dict(Counter(str(s.get("age") or "?") for s in m.values()).most_common(12)),
                       "emotions": dict(emo), "license": LICENSE.get(d.name, "CC BY 4.0" if d.name == "zeroth" else "?")}
    (BANK / "index.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:11s} {v['speakers']:6d}명 {v['hours']:7.1f}시간  성별 {v['gender']}  감정 {len(v['emotions'])}종  {v['license']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", choices=[*SOURCES, "summary"])
    ap.add_argument("--raw", default="/root/bank_raw", help="원본 내려받을 곳 (Pod 컨테이너 디스크: 빠르지만 Pod 끄면 지워짐)")
    ap.add_argument("--keep_raw", action="store_true")
    a = ap.parse_args()
    for s in a.sources:
        if s == "summary":
            summary()
            continue
        t = time.time()
        raw = Path(a.raw) / s
        try:
            r = SOURCES[s](raw)
            print(f"[bank] === {s} 완료 {r} · {time.time() - t:.0f}초", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[bank] === {s} 실패: {e!r}", flush=True)
        finally:
            if not a.keep_raw:
                shutil.rmtree(raw, ignore_errors=True)
    print("[bank] === 전부 끝", flush=True)


if __name__ == "__main__":
    main()
