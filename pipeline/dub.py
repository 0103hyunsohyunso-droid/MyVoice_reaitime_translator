"""영상 더빙 (12-08 시작): 한국 드라마·숏츠 영상 → 나오는 사람마다 그 사람 목소리 그대로 다른 언어로.
대사만 바꾸고 배경음악·효과음은 그대로 둔다 (12-08 사용자: '완전히 바꾸기', 영상 파일 먼저).

순서 (run)
  1 소리 꺼내기        ffmpeg → 44.1 kHz 스테레오
  2 대사 / 배경 나누기  Demucs htdemucs_ft 의 'vocals' = 대사, 나머지 = 배경음악·효과음 (마지막에 다시 깔기)
  3 받아쓰기           whisper large-v3-turbo, 낱말마다 시각 · 놓친 곳만 한 번 더 (빠르게 겹치는 말)
                      노래(OST) 가사(AST 소리 분류) · 이미 바꿀 언어로 한 대사(예: 영어)는 더빙하지 않고 원래 소리 그대로
  4 화자 나누기        말소리를 1.5초 창으로 훑어 창마다 목소리 특징(ECAPA+WeSpeaker) → 비슷한 창끼리 묶기
                      → 낱말마다 투표 (쉼 없이 바뀌어도 잡게) · 사람마다 대사만 남긴 트랙(speakers/spk*_track.wav)
                      → 한 사람이 감정 때문에 여러 묶음으로 나뉜 것 합치기 (merge_similar)
                      → (배우 목록을 주면) 목록의 배우와 맞추기 — pipeline/actor_bank
  5 목소리 맞추기      사람마다 대사 조각을 이어 참조(최대 25초) + 그 사람 ECAPA 평균 쪽으로 참조 조절 (앱과 같은 ref_tune)
                      목록 배우는 장면을 건너 모은 참조를 쓰고, 참조가 다 찼으면 조절값을 다시 씀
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
MERGE_SIM = float(os.getenv("MYVOICE_DUB_MERGE", "0.55"))     # 같은 장면 안 두 묶음 중심이 이만큼 닮으면 한 사람 (1 = 안 함)
PITCH_RATIO = 1.7                  # … 단 목소리 높이가 이보다 많이 다르면 안 합침 (남녀는 보통 2배 안팎)
# 12-08 드라마 5장면(대사로 정답 붙임): 한 사람이 나뉜 묶음끼리 0.10~0.67 · 다른 사람끼리 0.38 이하,
#   연습 장면 4개 다른 사람끼리 0.49 이하 → 0.55. (WavLM 은 엄마~딸 0.96 처럼 다른 사람도 높아서 못 씀 · CAM++ 도 안 나음)
SONG_CHECK = os.getenv("MYVOICE_DUB_SONG", "1") == "1"   # 노래(OST) 가사는 더빙하지 않고 원래 소리 그대로
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"    # AudioSet 527가지 소리 분류 (BSD-3, 약 350 MB, 처음 한 번 받음)
SONG_MIN = 0.15                    # 노래·음악 점수가 이 이상이고 '말' 점수보다 높으면 노래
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
def ref_clips(voc22: np.ndarray, sr: int, pieces: list[tuple[float, float]], max_s: float = REF_MAX_S) -> list[np.ndarray]:
    """참조로 쓸 말 조각: 긴 것부터(말이 또렷한 편) 앞뒤 무음 자르고 크기 맞춤, 0.4초 미만은 버림, 합이 max_s 될 때까지."""
    import librosa
    from pipeline import voice_learn as VL
    ys, acc = [], 0.0
    for a, b in sorted(pieces, key=lambda p: -(p[1] - p[0])):
        y = voc22[int(max(0, a - 0.05) * sr): int((b + 0.05) * sr)]
        y = librosa.effects.trim(y, top_db=35)[0]
        if len(y) < 0.4 * sr:
            continue
        ys.append(VL.normalize(y, sr))
        acc += len(y) / sr
        if acc >= max_s:
            break
    return ys


def speaker_ref(voc22: np.ndarray, sr: int, pieces: list[tuple[float, float]], path: Path) -> float:
    """그 사람 대사 조각을 0.15초 쉼으로 이어 참조 녹음 (앱의 등록 녹음 참조와 같은 방식). 길이(초)."""
    import soundfile as sf
    ys = ref_clips(voc22, sr, pieces)
    gap = np.zeros(int(0.15 * sr), np.float32)
    y = np.concatenate([x for c in ys for x in (c, gap)])[: int(REF_MAX_S * sr)] if ys else np.zeros(sr, np.float32)
    sf.write(path, y, sr)
    return round(sum(len(c) for c in ys) / sr, 1)


def voice_pitch(y16: np.ndarray, spans: list[tuple[float, float]], max_s: float = 12.0) -> float:
    """목소리 높이 (가운데 F0, Hz): 긴 조각부터 max_s 초만 잼 (pyin 이 느려서). 못 재면 0."""
    import librosa
    f0s, acc = [], 0.0
    for a, b in sorted(spans, key=lambda p: -(p[1] - p[0])):
        x = y16[int(a * SR16): int(b * SR16)]
        if len(x) < int(0.3 * SR16):
            continue
        f, v, _ = librosa.pyin(x, fmin=70, fmax=500, sr=SR16, frame_length=1024, hop_length=160)
        f0s += list(f[v & ~np.isnan(f)])
        acc += b - a
        if acc >= max_s:
            break
    return float(np.median(f0s)) if f0s else 0.0


def _ratio(f1: float, f2: float) -> float:
    return max(f1, f2) / min(f1, f2) if f1 > 0 and f2 > 0 else 1.0


def relabel(words: list[dict], wlab: list[int], mp: dict | None = None) -> tuple[list[int], dict]:
    """번호 바꾸기(mp: 옛 번호 → 합칠 번호) 뒤 말을 많이 한 순서로 0, 1, … 다시 매김 → (새 번호들, {옛: 새})."""
    mp = mp or {}
    lab = [mp.get(l, l) for l in wlab]
    talk = {}
    for w, l in zip(words, lab):
        talk[l] = talk.get(l, 0.0) + w["end"] - w["start"]
    rn = {k: n for n, k in enumerate(sorted(talk, key=lambda k: -talk[k]))}
    return [rn[l] for l in lab], {o: rn[mp.get(o, o)] for o in set(wlab)}


def _talk_spans(words: list[dict], wlab: list[int]) -> tuple[dict, dict]:
    talk, spans = {}, {}
    for w, l in zip(words, wlab):
        talk[l] = talk.get(l, 0.0) + w["end"] - w["start"]
    for c in chunks_of(words, wlab):
        spans.setdefault(c["spk"], []).append((c["start"], c["end"]))
    return talk, spans


def merge_similar(y16: np.ndarray, words: list[dict], wlab: list[int], cents: dict,
                  th: float = MERGE_SIM) -> tuple[list[int], dict, list]:
    """6 같은 장면 안에서 한 사람이 여러 묶음으로 나뉜 것 합치기 (12-08 드라마: 술 취한 여배우 한 사람이 6묶음).
    묶음 중심끼리 평균 닮은 정도가 th 이상이고 목소리 높이가 PITCH_RATIO 배 안이면 합침 (가장 닮은 쌍부터 차례로).
    → (새 번호들, 새 중심 {번호: 단위 벡터}, 합친 기록 [[묶음들], [묶음들], 닮은 정도])"""
    C = {int(k): unit(v) for k, v in cents.items()}
    if len(C) < 2 or th >= 1:
        return wlab, C, []
    talk, spans = _talk_spans(words, wlab)
    f0 = {}

    def gpitch(g):                                      # 묶음 무리의 높이 (말한 시간 가중 로그 평균, 필요할 때만 잼)
        for k in g:
            if k not in f0:
                f0[k] = voice_pitch(y16, spans.get(k, []))
        ks = [k for k in g if f0[k] > 0]
        return float(np.exp(sum(np.log(f0[k]) * talk[k] for k in ks) / sum(talk[k] for k in ks))) if ks else 0.0
    groups, done = [[k] for k in sorted(C)], []
    while len(groups) > 1:
        cand = sorted(((float(np.mean([C[a] @ C[b] for a in gi for b in gj])), i, j)
                       for i, gi in enumerate(groups) for j, gj in enumerate(groups) if i < j), reverse=True)
        best = next(((s, i, j) for s, i, j in cand
                     if s >= th and _ratio(gpitch(groups[i]), gpitch(groups[j])) <= PITCH_RATIO), None)
        if best is None:
            break
        s, i, j = best
        done.append([sorted(groups[i]), sorted(groups[j]), round(s, 3)])
        groups[i] = groups[i] + groups.pop(j)
    if not done:
        return wlab, C, []
    new, o2n = relabel(words, wlab, {k: g[0] for g in groups for k in g})
    cn = {o2n[g[0]]: unit(sum(C[k] * max(talk.get(k, 0.0), 0.1) for k in g)) for g in groups}
    return new, cn, done


def speech_rate(text: str, talk_s: float) -> float:
    """말 빠르기 (음절/초): 한글·한자·가나 한 글자 = 1, 로마자 모음 묶음 = 1.5 (영어 한 음절이 더 길어 대략 맞춤).
    12-09 드라마 5장면: 보통 대사 4.6~6.0 · 울거나 웃는 대사 3.0~3.7 · 말이 아닌 묶음(웃음·숨·노래·섞인 조각) 1.2~2.4."""
    import re
    n = sum(1 for ch in text if "가" <= ch <= "힣" or "一" <= ch <= "鿿" or "぀" <= ch <= "ヿ")
    return (n + 1.5 * len(re.findall(r"[aeiouyAEIOUY]+", text))) / max(float(talk_s), 0.1)


def bank_assign(B, y16: np.ndarray, words: list[dict], wlab: list[int], cents: dict, log=_log,
                scene: str = "") -> tuple[list[int], dict]:
    """배우 목록(pipeline/actor_bank)과 맞추기 (규칙은 actor_bank 맨 위 설명): match·borrow·attach 로 같은 배우가 된
    묶음들은 한 사람으로 합치고, 남은 큰 말 묶음은 새 배우. 후보(maybe)는 자기 목소리 그대로 두고 목록에 적어만 둠.
    → (새 번호들, {새 번호: {actor, how: match|borrow|attach|new|maybe, sim, cen, f0, talk, spans, learn}})
    learn=True(match·new)만 목록을 바꿈 (참조·중심에는 처음 맞춘 묶음 소리만 — 붙은 조각은 빼고)."""
    from pipeline import actor_bank as AB
    talk, spans = _talk_spans(words, wlab)
    text, span_s = {}, {}
    for c in chunks_of(words, wlab):
        text[c["spk"]] = text.get(c["spk"], "") + c["text"]
        span_s[c["spk"]] = span_s.get(c["spk"], 0.0) + c["end"] - c["start"]
    labs = sorted(talk, key=lambda k: -talk[k])
    people = {k: {"cen": cents[k], "talk": talk[k], "f0": voice_pitch(y16, spans.get(k, [])),
                  "rate": round(speech_rate(text.get(k, ""), span_s.get(k, 0.0)), 2)} for k in labs if k in cents}
    got = B.assign(people)
    joined = {k: g for k, g in got.items() if g[0] and g[1] in ("match", "borrow", "attach")}
    first = {}
    for k in labs:
        if k in joined:
            first.setdefault(joined[k][0], k)
    new, o2n = relabel(words, wlab, {k: first[joined[k][0]] for k in joined})
    out = {}
    for k in labs:
        a, how, sim = got.get(k, (None, "", 0.0))
        if a and how in ("match", "borrow"):
            out[o2n[k]] = {"actor": a, "how": how, "sim": sim, "cen": people[k]["cen"], "f0": people[k]["f0"],
                           "talk": round(talk[k], 1), "spans": spans.get(k, []), "learn": how == "match"}
    for k in labs:
        a, how, sim = got.get(k, (None, "", 0.0))
        if a and how == "attach":
            out.setdefault(o2n[k], {"actor": a, "how": how, "sim": sim, "cen": None, "f0": 0.0, "learn": False})
            log(f"배우 목록: 묶음 {k} → {B.info(a)['name']} 에 붙임 (닮은 정도 {sim})")
        elif a and how == "maybe":
            out[o2n[k]] = {"actor": a, "how": how, "sim": sim, "learn": False}
            B.note(a, scene, "maybe", sim, talk[k], who=f"사람 {o2n[k]}")
    for k in labs:
        if k in people and not AB.speaks(people[k]):
            log(f"배우 목록: 묶음 {k} 은 말 빠르기 {people[k]['rate']}음절/초 (기준 {AB.RATE_MIN}) — 말이 아닌 소리로 보고 목록과 짝짓지 않음")
    talk2, _ = _talk_spans(words, new)
    for k in labs:
        n = o2n[k]
        if n not in out and k in people and AB.speaks(people[k]) and talk2.get(n, 0.0) >= AB.NEW_MIN_S:
            a = B.add(people[k]["f0"])
            out[n] = {"actor": a, "how": "new", "sim": 0.0, "cen": people[k]["cen"], "f0": people[k]["f0"],
                      "talk": round(talk[k], 1), "spans": spans.get(k, []), "learn": True}
    for n, o in sorted(out.items()):
        name = B.info(o["actor"])["name"]
        if o["how"] == "maybe":
            log(f"배우 목록: 사람 {n} 은 {name} 와 닮음 {o['sim']} — 다른 사람일 수 있어(기준 {AB.SURE} 밑) 이 장면 자기 목소리로 함 (확인 필요)")
            continue
        if o["how"] == "borrow":
            B.note(o["actor"], scene, "borrow")
        log(f"배우 목록: 사람 {n} = {name} ({ {'match': '같은 배우', 'borrow': '목소리만 빌려 씀', 'attach': '붙임', 'new': '새 배우'}[o['how']] }"
            + (f", 닮은 정도 {o['sim']}" if o["sim"] else "") + ")")
    return new, out


EMPTY_PEAK = 0.01                  # Gemini 소리가 이보다 작으면 말이 없는 것 (보통 말소리 최고값 0.3~0.9)


def empty_dub(g: dict, peak: float = EMPTY_PEAK) -> bool:
    """Gemini 가 말 없이 (거의) 무음만 돌려준 대사 ('음...', '흐흐흐', '아' 같은 추임새·웃음).
    12-09 드라마 5장면 186줄 중 7줄: 최고값 0.002 인 무음 7~9초가 와서 더빙 자리를 차지하고 다음 대사를 밀었고,
    배우의 원래 웃음·추임새는 지워졌음 → 더빙하지 않고 원래 소리를 그대로 둠."""
    y = g.get("y")
    if y is None or not len(y) or g.get("keep"):
        return False
    return not str(g.get("out", "")).strip() or float(np.abs(y).max()) < peak


def already_target(text: str, target: str) -> bool:
    """이미 바꿀 언어로 한 대사인지 (12-08 드라마: 한 사람이 영어로 말함 → 영어로 '통역'해서 배우 목소리로 바꿀 까닭이 없음).
    지금은 영어만: 한글이 하나도 없고 글자 대부분(80%↑)이 로마자. 그런 대사는 원래 목소리 그대로 둔다."""
    if target != "en":
        return False
    t = "".join(ch for ch in text if ch.isalpha())
    if not t or any("가" <= ch <= "힣" or "ㄱ" <= ch <= "ㆎ" for ch in t):
        return False
    latin = sum(ch.isascii() for ch in t)
    return latin >= 3 and latin / len(t) >= 0.8


_ast = {}
_SONG_LABELS = ("Music", "Singing", "Song", "Vocal music", "Male singing", "Female singing", "Child singing", "Choir")


def song_scores(y16: np.ndarray, lines: list[dict]) -> list[tuple[float, float]] | None:
    """문장마다 (말 점수, 노래·음악 점수 중 가장 높은 것) — 대사 소리(vocals)를 AudioSet 분류(AST)에. 못 쓰면 None.
    12-08 드라마 한 장면: OST 가사 6줄 = 말 0.03~0.19 · 노래/음악 0.15~0.54, 대사 70여 줄(액션 장면 포함) = 음악 0.10 이하."""
    import torch
    try:
        if "m" not in _ast:
            from transformers import ASTFeatureExtractor, ASTForAudioClassification
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = ASTForAudioClassification.from_pretrained(AST_MODEL).eval().to(dev)
            lab = {v: int(k) for k, v in m.config.id2label.items()}
            _ast.update(fe=ASTFeatureExtractor.from_pretrained(AST_MODEL), m=m, dev=dev, speech=lab["Speech"],
                        song=[lab[k] for k in _SONG_LABELS if k in lab])
    except Exception as e:                                             # 모델을 못 받으면 노래 확인 없이 계속
        _log(f"노래 알아보기 모델을 못 써서 건너뜀: {e!r}"[:200])
        return None
    out = []
    for L in lines:
        x = y16[int(L["start"] * SR16): int(L["end"] * SR16)]
        x = np.pad(x, (0, max(0, SR16 - len(x))))
        with torch.no_grad():
            f = _ast["fe"](x, sampling_rate=SR16, return_tensors="pt").to(_ast["dev"])
            pr = torch.sigmoid(_ast["m"](**f).logits[0]).float().cpu().numpy()
        out.append((float(pr[_ast["speech"]]), float(max(pr[i] for i in _ast["song"]))))
    return out


def is_song(speech_p: float, song_p: float) -> bool:
    return song_p >= SONG_MIN and song_p > speech_p


def song_flags(spans: list[tuple[float, float]], scores: list[tuple[float, float]], near_s: float = 15.0) -> list[bool]:
    """노래 같은 문장(is_song)이 혼자 뚝 떨어져 있으면 음악이 깔린 대사로 봄: near_s 초 안에 노래 같은 문장이 또 있거나,
    3초 넘게 길고 노래 점수가 말의 2배 이상이어야 노래. (12-08 술집 장면: 배경 음악 때문에 '누나,' · '고맙습니다.' 가
    30초 떨어져 하나씩 노래처럼 나옴 · 재회 장면 OST 가사는 6줄이 몇 초 간격으로 이어짐)"""
    like = [is_song(sp, so) for sp, so in scores]
    gap = lambda i, j: max(0.0, max(spans[i][0], spans[j][0]) - min(spans[i][1], spans[j][1]))
    return [like[i] and (any(like[j] and gap(i, j) <= near_s for j in range(len(spans)) if j != i)
                         or (spans[i][1] - spans[i][0] >= 3.0 and scores[i][1] >= 2 * scores[i][0]))
            for i in range(len(spans))]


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


# 대사를 Gemini 에 들려주는 방식 (12-09)
#   realtime : 실시간 속도로 조금씩 (기본)
#   whole    : 대사를 통째로 한 번에 보낸 뒤 무음을 이어 보냄. 12-09 시험(5줄 × 2번): 그래도 Gemini 는 첫 낱말을 말하고
#              0.6~1.2초 쉬었다 나머지를 말함 → 듣는 속도 탓이 아니라 실시간 통역 모델의 버릇. 쉼은 GAP_IN_S 로 줄임
DUB_FEED = os.getenv("MYVOICE_DUB_FEED", "realtime")
GAP_IN_S = 0.18      # 목소리 바꾸기 전에 문장 안 쉼을 이 길이까지 줄임 (쉼표 정도는 남음)
BLIP_S = 0.07        # 앞뒤가 조용한 이보다 짧은 소리 조각은 뺌 (숨 · 더듬는 소리)


async def _translate_one(y16: np.ndarray, target: str, max_tail_s: float = 8.0, system: str | None = None,
                         feed: str | None = None) -> dict:
    """한 문장 통역: 대사를 Gemini Live 에 넣고(DUB_FEED), 말이 끝난 뒤 소리가 1.5초 안 오면 끝."""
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
        whole = (feed or DUB_FEED) != "realtime"
        for i in range(0, len(pcm), n):
            await lt.send(pcm[i:i + n].tobytes())
            if not whole:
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
def squeeze(y: np.ndarray, sr: int, max_gap: float = 0.25, top_db: float = 40, min_part: float = 0.0) -> np.ndarray:
    """문장 안의 긴 쉼(max_gap 초 넘게)을 max_gap 으로 줄임 — 빠르게 하기 전에 먼저 (목소리는 그대로).
    min_part: 앞뒤가 조용한 이보다 짧은 소리 조각은 뺌 (Gemini 가 낸 '흡'·'트' 같은 숨·더듬는 소리, 12-09)"""
    import librosa
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    if min_part > 0 and len(iv) > 1:
        keep = [(a, b) for a, b in iv if (b - a) / sr >= min_part]
        iv = np.array(keep) if keep else iv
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


def run(video: str | Path, out: str | Path, target: str = "en", tune: bool = True, log=_log, progress=None,
        bank: str | None = None, scene: str | None = None) -> dict:
    """영상 하나 더빙. 결과: out/dubbed.mp4 · dub_mix.wav · lines.json · lines/*.wav
    · speakers/spk*_ref.wav (목소리 참조) · spk*_track.wav (그 사람 대사만 남긴 원래 소리) · spk*_dub.wav (그 사람 더빙만)
    · nonspeech.wav (말 밖의 목소리: 웃음 · 숨, 더빙에 다시 깖) · subs_<언어>.vtt/.srt · subs_ko.vtt/.srt (자막, 영상에도 넣음)
    bank: 배우 목록 이름 (pipeline/actor_bank). 주면 장면을 건너 같은 배우를 알아보고 그 배우 목소리(참조·조절값)를 계속 씀.
    scene: 목록에 적을 장면 이름 (없으면 영상 파일 이름)."""
    import shutil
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
    n_diar = len(set(wlab))
    wlab, cents, merged = merge_similar(y16, words, wlab, dinfo.get("centroids", {}))
    for g1, g2, s_ in merged:
        log(f"한 사람이 나뉜 것 합침: 묶음 {g1} + {g2} (닮은 정도 {s_})")
    B, bank_of, scene = None, {}, scene or Path(video).stem
    if bank:
        from pipeline import actor_bank as AB
        B = AB.Bank(bank)
        wlab, bank_of = bank_assign(B, y16, words, wlab, cents, log=log, scene=scene)
    chunks = chunks_of(words, wlab)                  # 쉼 · 사람이 바뀌는 곳에서 자름
    labels = [c["spk"] for c in chunks]
    lines = lines_of(chunks, labels)
    for L in lines:                                  # 이미 바꿀 언어로 한 대사(예: 영어) → 통역·더빙 없이 원래 목소리
        if already_target(L["text"], target):
            L["keep"] = "lang"
    if SONG_CHECK and lines:                         # 노래(OST) 가사 → 더빙하지 않고 원래 노래 그대로
        rest_ = [L for L in lines if not L.get("keep")]
        sc_ = song_scores(y16, rest_) or []
        for L, (sp, so), f in zip(rest_, sc_, song_flags([(L["start"], L["end"]) for L in rest_], sc_) if sc_ else []):
            L.update(speech_p=round(sp, 2), song_p=round(so, 2))
            if f:
                L["keep"] = "song"
                log(f"노래로 보여 그대로 둠: {L['start']:.1f}초 '{L['text'][:30]}' (말 {sp:.2f} · 노래 {so:.2f})")
    T["asr_diar"] = round(time.time() - t1, 1)
    spks = sorted(set(labels))
    log(f"받아쓰기 · 화자 나누기 {T['asr_diar']}초: 조각 {len(chunks)} · 사람 {len(spks)}명 (처음 {n_diar}명) · "
        f"통역할 문장 {sum(not L.get('keep') for L in lines)} (원래 그대로: 이미 {target} "
        f"{sum(L.get('keep') == 'lang' for L in lines)} · 노래 {sum(L.get('keep') == 'song' for L in lines)})"
        f" · 두 번째 받아쓰기로 더한 낱말 {n2}")

    t2 = time.time()
    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=REF_MAX_S, extra_time=2.0, out_gain=0.7, env_cap_db=0.0)
    ck, cfg = _base()
    y22 = librosa.resample(v_mono, orig_sr=SR_MIX, target_sr=22050)
    vcs, shared, spk_info = {}, None, {}
    for si, s in enumerate(spks):
        P("voices", si, len(spks))
        pieces = [(c["start"], c["end"]) for c, l in zip(chunks, labels) if l == s]
        talk_s = round(sum(b - a for a, b in pieces), 1)
        ref = out / "speakers" / f"spk{s}_ref.wav"
        speaker_track(y22, 22050, pieces, out / "speakers" / f"spk{s}_track.wav")
        segs = [y16[int(a * SR16): int(b * SR16)] for a, b in pieces if b - a >= MIN_EMB_S]
        target_e = unit(np.mean([unit(emb_ecapa(x)) for x in segs], 0)).astype(np.float32) if segs else None
        bo = bank_of.get(s)
        maybe = bo if bo and bo["how"] == "maybe" else None
        if maybe:                                     # 후보: 목록 배우와 닮았지만 확실하지 않음 → 자기 목소리
            bo = None
        if bo and not bo.get("learn") and not B.ref_path(bo["actor"]).exists():
            bo = None                                 # 빌릴 참조가 없으면 자기 목소리
        grew = False
        if bo:                                        # 목록 배우: 그 배우 참조를 씀
            a_ = bo["actor"]
            if bo.get("learn"):                       # match·new 만 목록을 바꿈: 처음 맞춘 묶음 소리로만 (붙은 조각은 뺌)
                own = bo.get("spans") or pieces
                segs_b = [y16[int(a * SR16): int(b * SR16)] for a, b in own if b - a >= MIN_EMB_S]
                e_b = unit(np.mean([unit(emb_ecapa(x)) for x in segs_b], 0)).astype(np.float32) if segs_b else None
                B.observe(a_, scene, bo.get("talk", talk_s), cen=bo["cen"], ecapa=e_b, f0=bo["f0"])
                grew = B.grow_ref(a_, ref_clips(y22, 22050, own))
            shutil.copy(B.ref_path(a_), ref)
            ref_s = round(B.ref_len(a_), 1)
            goal = B.ecapa(a_)
        else:
            ref_s = speaker_ref(y22, 22050, pieces, ref)
            goal = target_e
        vc = StreamVC(ck, cfg, str(ref), params=p, models=shared)
        if shared is None:
            shared = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        tuned, reused = False, False
        if tune and goal is not None and ref_s >= 3.0:
            if bo and not grew and B.tune_path(bo["actor"]).exists() and \
                    ref_tune.load(vc, B.tune_path(bo["actor"]), B.ref_path(bo["actor"])):
                tuned = reused = True                 # 참조가 그대로라 전에 만든 조절값을 다시 씀 (약 45초 아낌)
            else:
                ref_tune.tune(vc, goal, log=lambda m: None)
                tuned = True
                if bo:
                    ref_tune.save(vc, B.tune_path(bo["actor"]), B.ref_path(bo["actor"]), info={"scene": scene})
        vcs[s] = vc
        spk_info[s] = {"talk_s": talk_s, "ref_s": ref_s, "tuned": tuned}
        if bo:
            spk_info[s].update(actor=bo["actor"], actor_name=B.info(bo["actor"])["name"], actor_how=bo["how"],
                               actor_sim=bo["sim"], tune_reused=reused, ref_grew=grew)
        elif maybe:
            spk_info[s].update(maybe_actor=maybe["actor"], maybe_name=B.info(maybe["actor"])["name"],
                               maybe_sim=maybe["sim"])
        log(f"사람 {s}: 말한 시간 {talk_s}초 · 참조 {ref_s}초 · 맞추기 {'다시 씀' if reused else '함' if tuned else '안 함'}"
            + (f" · {B.info(bo['actor'])['name']}" if bo else ""))
    T["voices"] = round(time.time() - t2, 1)
    # 사람 찾기·목소리 준비까지의 결과 (뒤에서 멈춰도 누가 누구였는지 볼 수 있게)
    (out / "people.json").write_text(json.dumps({"speakers": spk_info, "merged": merged, "n_diar": n_diar,
                                                 "chunks": [dict(c, spk=l) for c, l in zip(chunks, labels)]},
                                                ensure_ascii=False, indent=1))

    t3 = time.time()
    todo = [L for L in lines if not L.get("keep")]
    P("translate", 0, len(todo))
    got = iter(asyncio.run(translate_lines(y16, todo, target, system=DUB_SYSTEM.format(lang=LANG_EN.get(target, target)),
                                           on_done=lambda d, n: P("translate", d, n))))
    gem = [{"y": np.zeros(0, np.float32), "sr": 24000, "src": L["text"], "out": L["text"], "keep": True}
           if L.get("keep") else next(got) for L in lines]
    n_empty = 0
    for L, g in zip(lines, gem):                      # 말 없이 무음만 온 대사 → 원래 소리(웃음·추임새) 그대로
        if empty_dub(g):
            L["keep"], g["y"] = "empty", np.zeros(0, np.float32)
            n_empty += 1
    if n_empty:
        log(f"Gemini 가 말 없이 무음만 준 대사 {n_empty}개 → 원래 소리 그대로 둠")
    P("tighten")
    n_tight = asyncio.run(tighten(y16, lines, gem, target, len(mix) / SR_MIX, log=log)) if RETRANSLATE else 0
    T["translate"] = round(time.time() - t3, 1)
    log(f"Gemini 통역 {len(todo)}문장 {T['translate']}초")
    if todo and all(g.get("error") for g in gem if not g.get("keep")):   # 한 줄도 못 받음 = 연결·키 문제 → 멈춤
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
        # 12-09: 목소리를 바꾸기 '전에' Gemini 영어의 문장 중간 쉼을 줄이고 숨·더듬는 짧은 조각을 뺌.
        #   Gemini 실시간 통역은 첫 낱말을 말하고 0.7~1.4초 기다렸다 나머지를 말함 ("I'm … sorry"). 대사를 통째로 먼저
        #   들려줘도 같았음(5줄 × 2번). 쉼을 그대로 목소리 바꾸기에 넣으면 다시 말이 시작되는 자리에서 '퍽'.
        x = squeeze(g["y"], g["sr"], max_gap=GAP_IN_S, min_part=BLIP_S)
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
    kept = [L for L in lines if L.get("keep")]       # 이미 바꿀 언어로 한 대사 → 원래 목소리 그대로
    if KEEP_NONSPEECH or kept:                        # 말 밖의 목소리(웃음 · 숨)도 원래 배우 소리 그대로
        dubbed = [c for c in chunks if not any(L["start"] - 1e-3 <= c["start"] and c["end"] <= L["end"] + 1e-3 for L in kept)]
        m = nonspeech_mask(dubbed, n_mix, SR_MIX)
        if not KEEP_NONSPEECH:                        # 말 밖 목소리는 빼고 그대로 둘 대사 자리만
            m = m * (1.0 - nonspeech_mask([{"start": L["start"], "end": L["end"]} for L in kept], n_mix, SR_MIX))
        keep = voc * m[:, None]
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
    tr_cues = sorted([(L["dub_at"], L["dub_at"] + L["dub_s"], L.get("tr", "")) for L in lines if L.get("dub_s")]
                     + [(L["start"], L["end"], L["text"]) for L in kept if L["keep"] == "lang"])   # 노래 가사는 자막 없음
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
    if B:                                             # 배우 목록은 더빙이 끝까지 된 장면만 남김 (중간에 멈추면 그대로)
        B.save()
        log(B.summary())
    res = {"video": str(video), "target": target, "seconds": round(total, 1), "times": T, "speakers": spk_info,
           "chunks": [dict(c, spk=l) for c, l in zip(chunks, labels)], "lines": lines,
           "diar": {"emb": DIAR_EMB if not _ws.get("off") else "ecapa", "th": DIAR_TH, "n_win": dinfo.get("n_win", 0)},
           "keep_nonspeech": KEEP_NONSPEECH, "retranslated": n_tight, "second_pass_words": n2,
           "merged": merged, "n_diar": n_diar, "kept_lines": len(kept), "song_lines": sum(L["keep"] == "song" for L in kept), "empty_lines": n_empty,
           "bank": {"name": B.name, "dir": str(B.dir)} if B else None}
    (out / "lines.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(f"끝: {T['total']}초 (영상 {total:.0f}초) → {out / 'dubbed.mp4'}")
    del vcs
    torch.cuda.empty_cache()
    return res
