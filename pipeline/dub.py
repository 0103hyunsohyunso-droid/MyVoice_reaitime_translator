"""영상 더빙 (12-08 시작): 한국 드라마·숏츠 영상 → 나오는 사람마다 그 사람 목소리 그대로 다른 언어로.
대사만 바꾸고 배경음악·효과음은 그대로 둔다 (12-08 사용자: '완전히 바꾸기', 영상 파일 먼저).

순서 (run)
  1 소리 꺼내기        ffmpeg → 44.1 kHz 스테레오
  2 대사 / 배경 나누기  Demucs htdemucs_ft 의 'vocals' = 대사, 나머지 = 배경음악·효과음 (마지막에 다시 깔기)
  3 받아쓰기           whisper large-v3-turbo, 낱말마다 시각 · 놓친 곳만 한 번 더 (빠르게 겹치는 말)
  4 화자 나누기        말소리를 1.5초 창으로 훑어 창마다 목소리 특징(ECAPA+WeSpeaker) → 비슷한 창끼리 묶기
                      → 낱말마다 투표 (쉼 없이 바뀌어도 잡게) · 사람마다 대사만 남긴 트랙(speakers/spk*_track.wav)
  5 목소리 맞추기      사람마다 대사 조각을 이어 참조(최대 25초) + 그 사람 ECAPA 평균 쪽으로 참조 조절 (앱과 같은 ref_tune)
  6 통역 + 목소리      문장(같은 사람이 이어 말한 조각들)마다 Gemini Live 통역(소리→소리, '원래 길이에 맞게 짧게' 지시문)
                      → 그 사람 목소리로 (Seed-VC)
  7 자리 맞추기        최대로 빨라도 넘칠 문장은 낱말 수를 정해 다시 통역(짧은 쪽) · 문장 안 긴 쉼을 줄이고, 그래도 원래 자리(다음 대사 시작 전까지)보다 길면 빠르게 (WSOLA, 높이 그대로, 최대 MAX_RATE배)
                      그래도 넘치면 다음 대사를 PUSH_S(1초)까지 늦게 시작 · 크기는 원래 대사 크기에 맞춤
  8 섞기 · 붙이기      배경음 + 새 대사 + 말 밖의 원래 목소리(웃음 · 숨) → 영상에 붙여 dubbed.mp4 (자막 2개 포함)

시험: scripts/drama_scene.py (공개 음성으로 만든 장면, 정답 있음) → scripts/dub_eval.py (채점 + 들어 보기 페이지)
실제 배우 목소리는 허락 문제가 있어서, 사용자가 직접 넣은 영상만 쓰고 결과는 공개하지 않는다.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

SR_MIX = 44100                     # 섞기 · 영상 소리
SR16 = 16000
PAUSE_S = float(os.getenv("MYVOICE_DUB_PAUSE", "0.25"))      # 낱말 사이 이만큼 쉬면 새 조각 (말하는 사람이 바뀔 수 있는 곳)
MIN_EMB_S = 0.6                    # 이보다 짧은 조각은 목소리 특징이 불안해서 옆 조각을 따라감
DIAR_EMB = os.getenv("MYVOICE_DUB_EMB", "ecapa+wespeaker")  # 화자 나누기용 목소리 특징: 'ecapa+wespeaker'(기본) 또는 'ecapa'
DIAR_TH = float(os.getenv("MYVOICE_DUB_DIAR_TH", "0.68"))    # 묶기 기준 (코사인 거리: 이보다 가까우면 같은 사람)
# 12-08 장면 3개(2명 · 3명 · 빠르게 주고받는 4명)에서 고름 (창 1.5초 · 작은 사람 4초). 세 장면 평균 맞힘 · 사람 수 맞은 장면:
#   ECAPA 만        기준 0.6 95.3% 2/3 · 0.7 96.5% 3/3 · 0.8 87.0% 1/3
#   WeSpeaker 만    기준 0.6 90.0% 1/3 · 0.7 97.0% 3/3 · 0.8 93.0% 2/3   (VoxCeleb ResNet34-LM)
#   CAM++ 87.5% · WeSpeaker CN-Celeb 87.4% (둘 다 사람 수를 자주 틀림)
#   ECAPA+WeSpeaker 기준 0.6 95.8% 2/3 · 0.65~0.7 97.0% 3/3 · 0.75 93.0% 2/3  ← 기준을 조금 바꿔도 덜 흔들려서 고름
#   같은 공개 음성(Zeroth)으로 만든 장면이라 진짜 드라마에서는 다시 재야 함
WESPEAKER = ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx")   # CC BY 4.0, 26 MB
WESPEAKER_DIR = Path(os.getenv("MYVOICE_WESPEAKER_DIR", "/root/models/wespeaker"))
LINE_GAP_S = 1.2                   # 같은 사람 조각 사이가 이보다 짧으면 한 문장으로 통역
LINE_MAX_S = 15.0
MIN_SPK_S = 4.0                    # 말한 시간이 이보다 짧은 '사람'은 가장 가까운 사람으로 합침 (잘못 나뉜 것) …
MIN_BIT_S = float(os.getenv("MYVOICE_DUB_MIN_BIT_S", "1.0"))  # … 단, 이만큼은 말했고
BIT_SIM = float(os.getenv("MYVOICE_DUB_BIT_SIM", "0.0"))      # 큰 사람들 누구와도 목소리가 이보다 덜 닮았으면 단역으로 따로 둠 (0 = 안 함)
BIT_MIX = float(os.getenv("MYVOICE_DUB_BIT_MIX", "1.0"))      # 두 사람 섞인 소리 같으면(둘의 합과 더 닮은 정도가 이보다 크면) 단역 아님
# 12-08 장면 4개(장면 4 = 6명 · 단역 둘)로 재 봄: 잘못 쪼개진 작은 묶음도 큰 사람과 닮음 0.04~0.53 · 섞임 -0.1~0.1 이라
#   진짜 단역(F: 0.375 · -0.05)과 갈리지 않음. 켜면 평균 96.8% → 93.6%, 사람 수 맞은 장면 3/4 → 0/4 → 기본은 끔
KEEP_NONSPEECH = os.getenv("MYVOICE_DUB_KEEP_NONSPEECH", "1") == "1"   # 받아 적은 말 밖의 목소리(웃음 · 숨 · 울음)는 원래대로 남김
MAX_RATE = float(os.getenv("MYVOICE_DUB_MAX_RATE", "1.25"))  # 자리보다 길 때 최대 이만큼 빠르게
PUSH_S = 1.0                       # 앞 더빙이 넘치면 다음 대사를 이만큼까지 늦게 시작 (그보다 넘치면 겹침)
REF_MAX_S = 25.0
TRANSLATE_PAR = 4                  # Gemini 통역 동시에 몇 문장


def _log(*a):
    print("[dub]", *a, flush=True)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


# ---------- 1 · 2 소리 꺼내기 · 나누기 ----------
def extract(video: str | Path, wav: str | Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "2", "-ar", str(SR_MIX), str(wav)],
                   check=True)


def separate(mix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mix (n, 2) 44.1 kHz → (대사, 나머지). 나머지 = 원래 소리 − 대사 (합치면 원래 소리 그대로)."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    m = get_model("htdemucs_ft").eval()
    x = torch.tensor(mix.T, dtype=torch.float32)
    ref = x.mean(0)
    xn = (x - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(m, xn[None], device="cuda" if torch.cuda.is_available() else "cpu",
                          shifts=1, split=True, overlap=0.25, progress=False)[0]
    voc = (out[m.sources.index("vocals")] * (ref.std() + 1e-8) + ref.mean() / len(m.sources)).cpu().numpy().T
    del m, out
    torch.cuda.empty_cache()
    return voc.astype(np.float32), (mix - voc).astype(np.float32)


# ---------- 3 · 4 받아쓰기 · 화자 나누기 ----------
_asr = {}


def asr_model():
    if "m" not in _asr:
        from faster_whisper import WhisperModel
        _asr["m"] = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    return _asr["m"]


def transcribe(y16: np.ndarray, lang: str = "ko", seg0: int = 0) -> list[dict]:
    """낱말 목록 [{start, end, w, seg, lp, nsp}] (whisper, 말 없는 곳은 건너뜀). lp = 문장 평균 확신 · nsp = 말이 아닐 확률."""
    segs, _ = asr_model().transcribe(y16, language=lang, word_timestamps=True, vad_filter=True, beam_size=5,
                                     condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in s.words or []:
            if w.end > w.start:
                words.append({"start": float(w.start), "end": float(w.end), "w": w.word, "seg": s.id + seg0,
                              "lp": round(float(s.avg_logprob), 3), "nsp": round(float(s.no_speech_prob), 3)})
    return words


SECOND_PASS = os.getenv("MYVOICE_DUB_SECOND_PASS", "1") == "1"
HALLU = ("감사합니다", "시청해 주셔서", "시청해주셔서", "구독", "좋아요", "MBC", "KBS", "SBS", "뉴스")   # whisper 가 조용한 곳에서 지어내는 말


def transcribe2(y16: np.ndarray, words: list[dict], lang: str = "ko") -> tuple[list[dict], int]:
    """두 번째 받아쓰기: 첫 번째가 놓친 곳(받아 적은 조각 밖)만 남겨 다시 받아 적음 — 빠르게 겹쳐 말하는 장면에서
    whisper 가 한 사람 말만 적고 다른 사람 말을 건너뛰는 일이 많음 (12-08 장면 3: 대사의 18%가 통역 안 되고 한국어로 남음).
    확신이 낮거나 지어낸 말 같은 문장은 버림. (합친 낱말, 더한 낱말 수)"""
    m = nonspeech_mask(chunks_of(words), len(y16), SR16, pad=(0.05, 0.08))
    extra = transcribe(y16 * m, lang, seg0=100000)
    by_seg = {}
    for w in extra:
        by_seg.setdefault(w["seg"], []).append(w)
    keep = []
    for ws in by_seg.values():
        txt = "".join(w["w"] for w in ws).strip()
        if ws[0]["lp"] < -1.0 or ws[0]["nsp"] > 0.6 or any(h in txt for h in HALLU) and len(txt) < 16:
            continue
        keep += [w for w in ws if not any(min(w["end"], v["end"]) - max(w["start"], v["start"]) > 0.05 for v in words)]
    return sorted(words + keep, key=lambda w: w["start"]), len(keep)


def chunks_of(words: list[dict], labels: list[int] | None = None) -> list[dict]:
    """쉼(PAUSE_S 이상) · whisper 문장 경계 · (labels 가 있으면) 말하는 사람이 바뀌는 곳에서 자른 조각
    [{start, end, text, n, spk?}]."""
    out = []
    for i, w in enumerate(words):
        c = out[-1] if out else None
        lab = labels[i] if labels is not None else None
        if (c is None or w["start"] - c["end"] >= PAUSE_S or (w["seg"] != c["seg"] and w["start"] - c["end"] >= 0.12)
                or (labels is not None and lab != c["spk"])):
            out.append({"start": w["start"], "end": w["end"], "text": w["w"].strip(), "seg": w["seg"], "n": 1})
            if labels is not None:
                out[-1]["spk"] = lab
        else:
            c["end"], c["text"], c["seg"], c["n"] = w["end"], (c["text"] + w["w"]).strip(), w["seg"], c["n"] + 1
    return out


WIN_S, HOP_S = 1.5, 0.5            # 화자 나누기 창: 말소리를 1.5초 창으로 0.5초씩 옮기며 목소리 특징을 잼
MIN_RUN_S = 0.5                    # 이보다 짧게 끼어든 다른 사람은 잘못 붙은 것으로 보고 앞뒤 사람을 따라감
# 12-08 장면 4개 (창 1.0/1.5/2.0 × 끼어듦 0.5/0.8 × 기준 0.62/0.68/0.74): 창 1.5 · 0.5 · 0.68 이 평균 97.2% 로 가장 좋음
#   (0.8 은 96.8%: 장면 3 의 짧은 말이 앞뒤 사람에게 더 먹힘). 창 1.0 은 사람을 많이 쪼갬 (평균 88~96%)


def windows_of(chunks: list[dict]) -> list[tuple[float, float]]:
    """말소리 조각 안에서 겹치는 창 (차례 사이 쉼이 거의 없어도 사람이 바뀌는 곳을 잡으려고)."""
    wins = []
    for c in chunks:
        d = c["end"] - c["start"]
        if d < MIN_EMB_S:
            continue
        if d <= WIN_S * 1.4:
            wins.append((c["start"], c["end"]))
            continue
        t = c["start"]
        while t + WIN_S <= c["end"] + 1e-6:
            wins.append((t, t + WIN_S))
            t += HOP_S
        if wins[-1][1] < c["end"] - 0.25:
            wins.append((c["end"] - WIN_S, c["end"]))
    return wins


_ws = {}


def emb_wespeaker(y16: np.ndarray) -> np.ndarray:
    """WeSpeaker ResNet34 (VoxCeleb) 목소리 특징 256개 — ONNX, CPU. 처음 쓸 때 내려받음."""
    import torch
    import torchaudio
    if "s" not in _ws:
        import onnxruntime as ort
        f = WESPEAKER_DIR / WESPEAKER[1]
        if not f.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download(WESPEAKER[0], WESPEAKER[1], local_dir=str(WESPEAKER_DIR))
        _ws["s"] = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    w = torch.tensor(np.asarray(y16, np.float32))[None] * 32768.0     # WeSpeaker 는 16비트 크기로 받음
    fb = torchaudio.compliance.kaldi.fbank(w, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                                           sample_frequency=SR16)
    fb = (fb - fb.mean(0, keepdim=True))[None].numpy()
    s = _ws["s"]
    return s.run(None, {s.get_inputs()[0].name: fb})[-1][0]


def diar_emb(y16: np.ndarray) -> np.ndarray:
    """화자 나누기용 목소리 특징: ECAPA 와 WeSpeaker 를 각각 길이 1로 맞춰 이어 붙임 (= 두 닮은 정도의 평균)."""
    from pipeline.speaker_verify import emb_ecapa
    e = unit(emb_ecapa(y16))
    if DIAR_EMB == "ecapa" or _ws.get("off"):
        return e
    try:
        return np.concatenate([e, unit(emb_wespeaker(y16))]) / np.sqrt(2)
    except Exception as ex:                                            # 모델을 못 받으면 ECAPA 만
        _ws["off"] = True
        _log(f"WeSpeaker 를 못 써서 ECAPA 만 씀: {ex!r}"[:200])
        return e


def diarize(y16: np.ndarray, words: list[dict], th: float = DIAR_TH) -> tuple[list[int], dict]:
    """낱말마다 화자 번호 (0, 1, …, 말을 많이 한 순서).
    1 쉼으로 자른 조각 안을 1.5초 창으로 훑어 창마다 목소리 특징(diar_emb) → 2 비슷한 창끼리 묶기(코사인 평균 연결, th)
    → 3 중심을 다시 계산해 가장 가까운 중심에 다시 붙이기 · 말한 시간이 MIN_SPK_S 보다 짧은 사람은 합치기
    → 4 낱말마다 겹치는 창들의 투표 → 5 MIN_RUN_S 보다 짧게 끼어든 사람은 앞뒤를 따라감."""
    from sklearn.cluster import AgglomerativeClustering
    if not words:
        return [], {}
    wins = windows_of(chunks_of(words))
    if not wins:
        return [0] * len(words), {}
    E = np.array([unit(diar_emb(y16[int(a * SR16): int(b * SR16)])) for a, b in wins])
    lab = np.zeros(len(wins), int) if len(wins) == 1 else \
        AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=th).fit(E).labels_
    cover = lambda k: _covered([w for w, l in zip(wins, lab) if l == k])
    big = [k for k in sorted(set(lab)) if cover(k) >= MIN_SPK_S] or [max(set(lab), key=cover)]
    Cb = np.array([unit(E[lab == k].mean(0)) for k in big])
    clusters = []                               # 묶은 직후 모습 (단역을 따로 둘지 · 채점용)
    for k in sorted(set(lab)):
        c = unit(E[lab == k].mean(0))
        others = [i for i, b in enumerate(big) if b != k]
        sim = float(np.max([Cb[i] @ c for i in others], initial=-1.0))
        pair = max([float(unit(Cb[i] + Cb[j]) @ c) for i in others for j in others if i < j], default=-1.0)
        clusters.append({"k": int(k), "cover": round(cover(k), 2), "n": int((lab == k).sum()), "big": k in big,
                         "sim": round(sim, 3), "mix": round(pair - sim, 3),
                         "wins": [list(w) for w, l in zip(wins, lab) if l == k]})
    keep = [c["k"] for c in clusters if not c["big"] and c["cover"] >= MIN_BIT_S and c["sim"] < BIT_SIM
            and c["mix"] < BIT_MIX]
    allowed = set(big) | set(keep)
    for _ in range(5):
        ks = [k for k in sorted(set(lab)) if k in allowed] or [max(set(lab), key=cover)]
        C = np.array([unit(E[lab == k].mean(0)) for k in ks])
        new = np.array(ks)[np.argmax(E @ C.T, 1)]
        if np.array_equal(new, lab):
            break
        lab = new
    ks = sorted(set(lab))
    C = np.array([unit(E[lab == k].mean(0)) for k in ks])
    wl = []                                     # 낱말마다: 겹치는 창들의 '각 사람 중심과 닮은 정도'를 겹친 길이로 가중 평균
    for w in words:
        sc, tot = np.zeros(len(ks)), 0.0
        for (a, b), e in zip(wins, E):
            o = min(b, w["end"]) - max(a, w["start"])
            if o > 0:
                sc += o * (C @ e)
                tot += o
        if tot == 0:                            # 창이 안 닿은 낱말(아주 짧은 조각) → 시간이 가장 가까운 창
            j = int(np.argmin([min(abs(a - w["end"]), abs(w["start"] - b)) for a, b in wins]))
            sc = C @ E[j]
        wl.append(ks[int(np.argmax(sc))])
    wl = _smooth(words, wl)
    order = sorted(set(wl), key=lambda k: -sum(w["end"] - w["start"] for w, l in zip(words, wl) if l == k))
    remap = {k: n for n, k in enumerate(order)}
    cents = {remap[k]: C[ks.index(k)].tolist() for k in set(wl)}
    return [remap[l] for l in wl], {"centroids": cents, "n_win": len(wins), "clusters": clusters,
                                    "bits": [remap[k] for k in keep if k in remap]}


def _covered(spans: list[tuple[float, float]]) -> float:
    t, last = 0.0, -1e9
    for a, b in sorted(spans):
        a = max(a, last)
        if b > a:
            t += b - a
            last = b
    return t


def _smooth(words: list[dict], labels: list[int]) -> list[int]:
    """짧게(MIN_RUN_S 미만) 끼어든 사람 → 앞뒤 중 같은 쪽(없으면 앞) 사람으로."""
    labels = list(labels)
    for _ in range(3):
        runs, i = [], 0
        while i < len(labels):
            j = i
            while j + 1 < len(labels) and labels[j + 1] == labels[i]:
                j += 1
            runs.append((i, j))
            i = j + 1
        changed = False
        for r, (i, j) in enumerate(runs):
            if len(runs) == 1 or words[j]["end"] - words[i]["start"] >= MIN_RUN_S:
                continue
            prev = labels[runs[r - 1][0]] if r > 0 else None
            nxt = labels[runs[r + 1][0]] if r + 1 < len(runs) else None
            new = prev if prev is not None and (prev == nxt or nxt is None) else (prev if prev is not None else nxt)
            if new is not None and new != labels[i]:
                labels[i:j + 1] = [new] * (j - i + 1)
                changed = True
                break
        if not changed:
            break
    return labels


def lines_of(chunks: list[dict], labels: list[int]) -> list[dict]:
    """같은 사람이 이어 말한 조각들 → 통역 한 단위."""
    out = []
    for c, s in zip(chunks, labels):
        L = out[-1] if out else None
        if L and L["spk"] == s and c["start"] - L["end"] < LINE_GAP_S and c["end"] - L["start"] <= LINE_MAX_S:
            L["end"], L["text"] = c["end"], L["text"] + " " + c["text"]
        else:
            out.append({"start": c["start"], "end": c["end"], "spk": s, "text": c["text"]})
    return out


# ---------- 5 목소리 맞추기 ----------
def speaker_ref(voc22: np.ndarray, sr: int, pieces: list[tuple[float, float]], path: Path) -> float:
    """그 사람 대사 조각을 앞뒤 무음 자르고 0.15초 쉼으로 이어 참조 녹음 (앱의 등록 녹음 참조와 같은 방식). 길이(초)."""
    import librosa
    import soundfile as sf
    from pipeline import voice_learn as VL
    ys, acc = [], 0.0
    for a, b in sorted(pieces, key=lambda p: -(p[1] - p[0])):           # 긴 조각부터 (말이 또렷한 편)
        y = voc22[int(max(0, a - 0.05) * sr): int((b + 0.05) * sr)]
        y = librosa.effects.trim(y, top_db=35)[0]
        if len(y) < 0.4 * sr:
            continue
        ys += [VL.normalize(y, sr), np.zeros(int(0.15 * sr), np.float32)]
        acc += len(y) / sr
        if acc >= REF_MAX_S:
            break
    y = np.concatenate(ys)[: int(REF_MAX_S * sr)] if ys else np.zeros(sr, np.float32)
    sf.write(path, y, sr)
    return round(acc, 1)


def nonspeech_mask(chunks: list[dict], n: int, sr: int, pad: tuple = (0.12, 0.2), fade_s: float = 0.05) -> np.ndarray:
    """받아 적은 말(조각)이 있는 곳 = 0, 나머지 = 1 (경계는 부드럽게). 대사 소리에 곱하면 웃음 · 숨소리 · 울음처럼
    말이 아닌 목소리만 남음 → 더빙에 다시 깔아 줌."""
    from scipy.ndimage import uniform_filter1d
    m = np.ones(n, np.float32)
    for c in chunks:
        m[int(max(0.0, c["start"] - pad[0]) * sr): int((c["end"] + pad[1]) * sr)] = 0.0
    return uniform_filter1d(m, max(1, int(fade_s * sr)))


def _ts(t: float, vtt: bool) -> str:
    h, r = divmod(max(0.0, t), 3600)
    m, s_ = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{s_:06.3f}".replace(".", "." if vtt else ",")


def subtitles(cues: list[tuple[float, float, str]], path: Path) -> None:
    """[(시작, 끝, 글)] → .vtt (웹 페이지) 또는 .srt (영상 재생기)."""
    vtt = path.suffix == ".vtt"
    out = ["WEBVTT", ""] if vtt else []
    for i, (a, b, t) in enumerate([c for c in cues if c[2].strip()], 1):
        if not vtt:
            out.append(str(i))
        out += [f"{_ts(a, vtt)} --> {_ts(max(b, a + 0.5), vtt)}", t.strip(), ""]
    path.write_text("\n".join(out))


def speaker_track(y: np.ndarray, sr: int, pieces: list[tuple[float, float]], path: Path, pad: tuple = (0.08, 0.15),
                  fade_s: float = 0.03) -> None:
    """그 사람이 말한 곳만 남긴 대사 트랙 (영상과 같은 길이, 나머지는 조용히, 경계는 부드럽게).
    두 사람이 겹쳐 말한 곳은 둘 다 들림 (대사를 사람별로 떼어 내지는 않음)."""
    import soundfile as sf
    from scipy.ndimage import uniform_filter1d
    m = np.zeros(len(y), np.float32)
    for a, b in pieces:
        m[int(max(0.0, a - pad[0]) * sr): int((b + pad[1]) * sr)] = 1.0
    m = uniform_filter1d(m, max(1, int(fade_s * sr)))
    sf.write(path, (y * m).astype(np.float32), sr)


# ---------- 6 통역 ----------
LANG_EN = {"en": "English", "zh": "Chinese", "ja": "Japanese", "es": "Spanish", "fr": "French", "de": "German"}
# 더빙용 지시문: 원래 대사와 비슷한 시간에 말할 수 있게 짧게 (영어가 한국어보다 길어서 빨라지거나 넘침)
DUB_SYSTEM = ("You are dubbing a Korean TV drama into {lang}. Translate each line into natural spoken {lang} that can be said "
              "in about the same time as the original Korean line. Keep it short: drop filler words and repetition and prefer "
              "brief everyday phrasing, but keep the meaning and the emotion. Do not add anything.")


async def _translate_one(y16: np.ndarray, target: str, max_tail_s: float = 8.0, system: str | None = None) -> dict:
    """한 문장: Gemini Live 에 실시간 속도로 넣고, 말이 끝난 뒤 소리가 1.5초 안 오면 끝."""
    from pipeline.live_translate import OUT_SR, LiveTranslator
    audio, src, out = [], [], []
    last = {"t": None}
    from pipeline.live_translate import SYSTEM
    async with LiveTranslator(target=target, system=system or SYSTEM) as lt:
        async def recv():
            async for kind, val in lt.events():
                if kind == "audio":
                    audio.append(val)
                    last["t"] = time.monotonic()
                elif kind == "ko":
                    src.append(val)
                elif kind == "en":
                    out.append(val)
        rt = asyncio.create_task(recv())
        n = int(0.04 * SR16)
        pcm = (np.clip(y16, -1, 1) * 32767).astype("<i2")
        t0 = time.monotonic()
        for i in range(0, len(pcm), n):
            await lt.send(pcm[i:i + n].tobytes())
            await asyncio.sleep(max(0.0, t0 + (i + n) / SR16 - time.monotonic()))
        sil, t_end = bytes(2 * n), time.monotonic()
        while time.monotonic() - t_end < max_tail_s:                     # 통역이 끝날 때까지 무음을 이어 보냄
            await lt.send(sil)
            await asyncio.sleep(0.04)
            q = last["t"]
            if time.monotonic() - t_end > 1.0 and (q is None and time.monotonic() - t_end > 4.0 or q and time.monotonic() - q > 1.5):
                break
        rt.cancel()
    y = np.frombuffer(b"".join(audio), "<i2").astype(np.float32) / 32768 if audio else np.zeros(0, np.float32)
    return {"y": y, "sr": OUT_SR, "src": "".join(src).strip(), "out": "".join(out).strip()}


RETRANSLATE = os.getenv("MYVOICE_DUB_RETRANSLATE", "1") == "1"
# 자리에 안 들어가는 문장은 낱말 수를 정해 주고 한 번 더 통역 (짧은 쪽을 씀)
TIGHT_SYSTEM = (DUB_SYSTEM + " This line must be spoken within {sec:.1f} seconds, so use at most {n} {unit}. "
                "Shorten aggressively and keep only the core meaning.")
SPEAK_RATE = {"zh": (4.5, "Chinese characters"), "ja": (6.0, "kana-equivalent characters")}   # 그 밖은 초당 2.6 낱말


def budget(target: str, slot_s: float) -> tuple[int, str]:
    """자리(초)에 최대 빠르기(MAX_RATE)로 말할 수 있는 양: (개수, 단위)."""
    per_s, unit = SPEAK_RATE.get(target, (2.6, "words"))
    return max(2, int(slot_s * per_s * MAX_RATE)), unit


def slots_of(lines: list[dict], total: float) -> list[float]:
    """문장마다 들어갈 자리(초): 다음 대사 시작 + PUSH_S − 0.1 까지 (마지막은 영상 끝까지)."""
    out = []
    for i, L in enumerate(lines):
        nxt = next((x["start"] for x in lines[i + 1:] if x["start"] > L["start"]), None)
        out.append(max(0.3, (nxt + PUSH_S - 0.1 if nxt is not None else total) - L["start"]))
    return out


def speech_len(y: np.ndarray, sr: int) -> float:
    import librosa
    if not len(y):
        return 0.0
    return len(squeeze(librosa.effects.trim(y, top_db=40)[0], sr)) / sr


async def tighten(y16: np.ndarray, lines: list[dict], gem: list[dict], target: str, total: float, log=_log) -> int:
    """최대로 빠르게 해도 자리를 넘칠 문장 → 낱말 수를 정해 다시 통역해서 더 짧으면 바꿈. 바꾼 문장 수."""
    slots = slots_of(lines, total)
    todo = [i for i, g in enumerate(gem) if len(g["y"]) and speech_len(g["y"], g["sr"]) > slots[i] * MAX_RATE * 1.03]
    if not todo:
        return 0
    lang = LANG_EN.get(target, target)
    sem = asyncio.Semaphore(TRANSLATE_PAR)

    async def one(i):
        n, unit = budget(target, slots[i])
        L = lines[i]
        a, b = int(max(0, L["start"] - 0.1) * SR16), int((L["end"] + 0.15) * SR16)
        async with sem:
            try:
                return i, await _translate_one(y16[a:b], target, system=TIGHT_SYSTEM.format(lang=lang, sec=slots[i], n=n, unit=unit))
            except Exception as e:
                log(f"다시 통역 실패 {i}: {e!r}"[:160])
                return i, None
    done = 0
    for i, g2 in await asyncio.gather(*(one(i) for i in todo)):
        if g2 and len(g2["y"]) and speech_len(g2["y"], g2["sr"]) < speech_len(gem[i]["y"], gem[i]["sr"]) - 0.2:
            lines[i]["tr_long"] = gem[i]["out"]
            gem[i] = g2
            done += 1
    log(f"자리를 넘칠 문장 {len(todo)}개 다시 통역 → {done}개 더 짧아짐")
    return done


async def translate_lines(y16: np.ndarray, lines: list[dict], target: str, system: str | None = None,
                          on_done=None) -> list[dict]:
    sem = asyncio.Semaphore(TRANSLATE_PAR)
    n_done = [0]

    async def one(L):
        async with sem:
            a, b = int(max(0, L["start"] - 0.1) * SR16), int((L["end"] + 0.15) * SR16)
            for k in range(3):
                try:
                    r = await _translate_one(y16[a:b], target, system=system)
                    n_done[0] += 1
                    if on_done:
                        on_done(n_done[0], len(lines))
                    return r
                except Exception as e:                                    # 연결이 가끔 끊김 → 다시
                    _log(f"통역 다시 ({k + 1}/3): {e!r}"[:160])
                    await asyncio.sleep(1 + k)
            return {"y": np.zeros(0, np.float32), "sr": 24000, "src": "", "out": "", "error": True}
    return await asyncio.gather(*(one(L) for L in lines))


# ---------- 7 · 8 자리 맞추기 · 섞기 ----------
def squeeze(y: np.ndarray, sr: int, max_gap: float = 0.25, top_db: float = 40) -> np.ndarray:
    """문장 안의 긴 쉼(max_gap 초 넘게)을 max_gap 으로 줄임 — 빠르게 하기 전에 먼저 (목소리는 그대로)."""
    import librosa
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    if len(iv) < 2:
        return y
    parts, g = [], int(max_gap * sr)
    for k, (a, b) in enumerate(iv):
        if k:
            gap = a - iv[k - 1][1]
            parts.append(y[iv[k - 1][1]: iv[k - 1][1] + min(gap, g)])
        parts.append(y[a:b])
    return np.concatenate(parts)


def fit(y: np.ndarray, sr: int, slot_s: float) -> tuple[np.ndarray, float]:
    """자리보다 길면 빠르게 (WSOLA, 최대 MAX_RATE배). (소리, 쓴 배율)"""
    from pipeline.speech_rate import Stretcher
    d = len(y) / sr
    if d <= slot_s or slot_s <= 0:
        return y, 1.0
    rate = min(d / slot_s, MAX_RATE)
    st = Stretcher(sr)
    return np.concatenate([st.push(y, rate), st.flush()]), round(rate, 3)


def active_rms(y: np.ndarray, sr: int) -> float:
    import librosa
    e = librosa.feature.rms(y=y, frame_length=int(0.03 * sr), hop_length=int(0.01 * sr))[0]
    e = e[e > max(e.max() * 0.1, 1e-5)] if len(e) else e
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else 0.0


def run(video: str | Path, out: str | Path, target: str = "en", tune: bool = True, log=_log, progress=None) -> dict:
    """영상 하나 더빙. 결과: out/dubbed.mp4 · dub_mix.wav · lines.json · lines/*.wav
    · speakers/spk*_ref.wav (목소리 참조) · spk*_track.wav (그 사람 대사만 남긴 원래 소리) · spk*_dub.wav (그 사람 더빙만)
    · nonspeech.wav (말 밖의 목소리: 웃음 · 숨, 더빙에 다시 깖) · subs_<언어>.vtt/.srt · subs_ko.vtt/.srt (자막, 영상에도 넣음)"""
    import librosa
    import soundfile as sf
    import torch
    from pipeline import ref_tune
    from pipeline.speaker_verify import emb_ecapa
    from pipeline.vc_stream import StreamVC, VCParams
    from pipeline.vc_train import _base

    P = progress or (lambda stage, done=0, total=1: None)   # 진행 상황 (앱 서버: app/dub_jobs.py)
    from pipeline.live_translate import api_key
    api_key()                                         # Gemini 키가 없으면 몇 분 돌린 뒤가 아니라 바로 알림
    out = Path(out)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    (out / "speakers").mkdir(exist_ok=True)
    T = {}
    t0 = time.time()
    P("separate")
    extract(video, out / "orig.wav")
    mix, _ = sf.read(out / "orig.wav", dtype="float32")
    voc, rest = separate(mix)
    sf.write(out / "vocals.wav", voc, SR_MIX)
    sf.write(out / "rest.wav", rest, SR_MIX)
    T["separate"] = round(time.time() - t0, 1)
    log(f"대사/배경 나누기 {T['separate']}초")

    t1 = time.time()
    P("asr")
    v_mono = voc.mean(1)
    y16 = librosa.resample(v_mono, orig_sr=SR_MIX, target_sr=SR16)
    words = transcribe(y16)
    n2 = 0
    if SECOND_PASS:
        words, n2 = transcribe2(y16, words)
    wlab, dinfo = diarize(y16, words)
    chunks = chunks_of(words, wlab)                  # 쉼 · 사람이 바뀌는 곳에서 자름
    labels = [c["spk"] for c in chunks]
    lines = lines_of(chunks, labels)
    T["asr_diar"] = round(time.time() - t1, 1)
    spks = sorted(set(labels))
    log(f"받아쓰기 · 화자 나누기 {T['asr_diar']}초: 조각 {len(chunks)} · 사람 {len(spks)}명 · 통역할 문장 {len(lines)}"
        f" · 두 번째 받아쓰기로 더한 낱말 {n2}")

    t2 = time.time()
    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=REF_MAX_S, extra_time=2.0, out_gain=0.7, env_cap_db=0.0)
    ck, cfg = _base()
    y22 = librosa.resample(v_mono, orig_sr=SR_MIX, target_sr=22050)
    vcs, shared, spk_info = {}, None, {}
    for si, s in enumerate(spks):
        P("voices", si, len(spks))
        pieces = [(c["start"], c["end"]) for c, l in zip(chunks, labels) if l == s]
        ref = out / "speakers" / f"spk{s}_ref.wav"
        ref_s = speaker_ref(y22, 22050, pieces, ref)
        speaker_track(y22, 22050, pieces, out / "speakers" / f"spk{s}_track.wav")
        segs = [y16[int(a * SR16): int(b * SR16)] for a, b in pieces if b - a >= MIN_EMB_S]
        target_e = unit(np.mean([unit(emb_ecapa(x)) for x in segs], 0)).astype(np.float32) if segs else None
        vc = StreamVC(ck, cfg, str(ref), params=p, models=shared)
        if shared is None:
            shared = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        tuned = False
        if tune and target_e is not None and ref_s >= 3.0:
            ref_tune.tune(vc, target_e, log=lambda m: None)
            tuned = True
        vcs[s] = vc
        spk_info[s] = {"talk_s": round(sum(b - a for a, b in pieces), 1), "ref_s": ref_s, "tuned": tuned}
        log(f"사람 {s}: 말한 시간 {spk_info[s]['talk_s']}초 · 참조 {ref_s}초 · 맞추기 {'함' if tuned else '안 함'}")
    T["voices"] = round(time.time() - t2, 1)

    t3 = time.time()
    P("translate", 0, len(lines))
    gem = asyncio.run(translate_lines(y16, lines, target, system=DUB_SYSTEM.format(lang=LANG_EN.get(target, target)),
                                      on_done=lambda d, n: P("translate", d, n)))
    P("tighten")
    n_tight = asyncio.run(tighten(y16, lines, gem, target, len(mix) / SR_MIX, log=log)) if RETRANSLATE else 0
    T["translate"] = round(time.time() - t3, 1)
    log(f"Gemini 통역 {len(lines)}문장 {T['translate']}초")
    if lines and all(g.get("error") for g in gem):    # 한 줄도 못 받음 = 연결·키 문제 → 소리 없는 영상을 만들지 않고 멈춤
        raise RuntimeError("GEMINI 통역을 한 줄도 받지 못했어요 (연결 또는 키 문제)")

    t4 = time.time()
    n_mix = len(mix)
    track = np.zeros(int(n_mix / SR_MIX * 22050) + 22050 * 30, np.float32)
    by_spk = {s: np.zeros_like(track) for s in spks}   # 사람마다 더빙 소리만 (들어 보기용)
    starts = [L["start"] for L in lines]
    total = n_mix / SR_MIX
    free = 0.0                                        # 앞 더빙이 끝나는 시각 (넘친 만큼 다음 대사를 PUSH_S 까지 미룸)
    for i, (L, g) in enumerate(zip(lines, gem)):
        P("mix", i, len(lines))
        L.update(src=g["src"], tr=g["out"], error=g.get("error", False))
        sf.write(out / "lines" / f"{i:03d}_src.wav", y22[int(L["start"] * 22050): int(L["end"] * 22050)], 22050)
        if not len(g["y"]):
            L.update(dub_s=0.0, rate=1.0, over_s=0.0)
            continue
        sf.write(out / "lines" / f"{i:03d}_gem.wav", g["y"], g["sr"])
        vc = vcs[L["spk"]]
        torch.manual_seed(0)
        vc.reset()
        x = g["y"]
        step = g["sr"] // 10
        y = np.concatenate([vc.push(x[k:k + step], g["sr"]) for k in range(0, len(x), step)] + [vc.flush()])
        y = librosa.effects.trim(y, top_db=40)[0]
        sf.write(out / "lines" / f"{i:03d}_vc.wav", y, vc.sr)
        y = squeeze(y, vc.sr)                         # 긴 쉼부터 줄이고, 그래도 길면 빠르게
        t_in = L["start"] if free + 0.08 - L["start"] > PUSH_S else max(L["start"], free + 0.08)
        nxt = next((s for s in starts[i + 1:] if s > L["start"]), None)
        slot = max(0.3, (nxt + PUSH_S - 0.1 if nxt is not None else total) - t_in)   # 다음 대사를 조금 미룰 수 있음
        y, rate = fit(y, vc.sr, slot)
        r0, r1 = active_rms(y22[int(L["start"] * 22050): int(L["end"] * 22050)], 22050), active_rms(y, vc.sr)
        if r0 > 0 and r1 > 0:
            y = y * min(4.0, r0 / r1)
        a = int(t_in * 22050)
        track[a:a + len(y)] += y
        by_spk[L["spk"]][a:a + len(y)] += y
        free = t_in + len(y) / vc.sr
        L.update(dub_at=round(t_in, 2), dub_s=round(len(y) / vc.sr, 2), slot_s=round(slot, 2), rate=rate,
                 over_s=round(max(0.0, len(y) / vc.sr - slot), 2))
    dub44 = librosa.resample(track, orig_sr=22050, target_sr=SR_MIX)[:n_mix]
    final = rest + dub44[:, None]
    if KEEP_NONSPEECH:                                # 말 밖의 목소리(웃음 · 숨)는 원래 배우 소리 그대로
        keep = voc * nonspeech_mask(chunks, n_mix, SR_MIX)[:, None]
        sf.write(out / "nonspeech.wav", keep, SR_MIX)
        final = final + keep
    peak = np.abs(final).max()
    if peak > 0.98:
        final *= 0.98 / peak
    sf.write(out / "dub_mix.wav", final, SR_MIX)
    sf.write(out / "dub_voice.wav", dub44, SR_MIX)
    for s_, y_ in by_spk.items():
        sf.write(out / "speakers" / f"spk{s_}_dub.wav", np.clip(y_[: int(total * 22050)], -1, 1), 22050)
    P("finish")
    tr_cues = [(L["dub_at"], L["dub_at"] + L["dub_s"], L.get("tr", "")) for L in lines if L.get("dub_s")]
    ko_cues = [(L["start"], L["end"], L["text"]) for L in lines]
    for ext in ("vtt", "srt"):                        # 자막: 통역(더빙 소리 나오는 때) · 한국어 받아쓰기(원래 때)
        subtitles(tr_cues, out / f"subs_{target}.{ext}")
        subtitles(ko_cues, out / f"subs_ko.{ext}")
    iso = {"en": "eng", "zh": "zho", "ja": "jpn", "es": "spa", "fr": "fra", "de": "deu"}.get(target, "und")
    # 영상에 넣을 자막: 글이 하나라도 있는 것만 (빈 .srt 는 ffmpeg 가 못 읽어서 영상 만들기가 통째로 실패함)
    subs = [(f, lang) for f, lang, cues in ((out / f"subs_{target}.srt", iso, tr_cues), (out / "subs_ko.srt", "kor", ko_cues))
            if any(c[2].strip() for c in cues)]

    def mux(vcodec):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(out / "dub_mix.wav")]
        for f, _ in subs:
            cmd += ["-i", str(f)]
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
        for k in range(len(subs)):
            cmd += ["-map", f"{k + 2}:0"]
        cmd += [*vcodec, "-c:a", "aac", "-b:a", "192k", "-metadata:s:a:0", f"language={iso}"]
        if subs:
            cmd += ["-c:s", "mov_text"]
            for k, (_, lang) in enumerate(subs):
                cmd += [f"-metadata:s:s:{k}", f"language={lang}"]
        cmd += ["-shortest", "-movflags", "+faststart", str(out / "dubbed.mp4")]
        subprocess.run(cmd, check=True)
    try:
        mux(["-c:v", "copy"])                         # 영상은 그대로 (빠름)
    except subprocess.CalledProcessError:             # mp4 에 못 넣는 영상 방식이면 H.264 로 다시 (브라우저에서도 재생)
        mux(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
    T["voice_mix"] = round(time.time() - t4, 1)
    T["total"] = round(time.time() - t0, 1)
    res = {"video": str(video), "target": target, "seconds": round(total, 1), "times": T, "speakers": spk_info,
           "chunks": [dict(c, spk=l) for c, l in zip(chunks, labels)], "lines": lines,
           "diar": {"emb": DIAR_EMB if not _ws.get("off") else "ecapa", "th": DIAR_TH, "n_win": dinfo.get("n_win", 0)},
           "keep_nonspeech": KEEP_NONSPEECH, "retranslated": n_tight, "second_pass_words": n2}
    (out / "lines.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(f"끝: {T['total']}초 (영상 {total:.0f}초) → {out / 'dubbed.mp4'}")
    del vcs
    torch.cuda.empty_cache()
    return res
