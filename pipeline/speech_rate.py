"""말 빠르기 맞추기: 영어도 그 사람이 한국어를 말하는 빠르기로 (12-07).

왜: 말 빠르기도 '그 사람다움'이다. Gemini 는 빠르기를 일부만 따라 한다 (같은 문장을 한국어 ×0.79 / ×1 / ×1.15 로
    넣으면 영어는 3.32 / 3.44 / 3.93 음절/초 → 빨리 말하면 따라오지만 천천히 말하면 거의 안 느려짐).
    "천천히/빠르게 말해" 지시문은 거의 안 먹음 (−8%~+7%, 문장마다 흔들림 2.6~4.3 보다 작음).
    그래서 Gemini 영어를 받은 뒤 서버에서 늘이거나 줄인다.
    12-07 오프라인 (Gemini 가 따라 한 영어 한 문장): test2 ×0.945 WavLM 93.9 → 96.1 · test4 ×1.08 86.3 → 90.7.
기준 (1초에 말한 음절 수, 0.25초 넘는 쉼은 뺌 · 12-07 Pod 실측):
  한국어 낭독 KO_NORM 5.90 (Zeroth 115명 받아쓰기, 가운데 80% 5.09~6.66)
  영어 낭독   EN_NORM 3.93 (LibriTTS-R·VCTK 120명, 가운데 80% 3.15~5.07)
  목표 영어 빠르기 = EN_NORM × (그 사람 한국어 / KO_NORM). 그 사람 한국어 = 등록 녹음 '평온' 대본 낭독.
실시간 한계: Gemini 가 소리를 실제 속도의 약 1.08배로 보냄 → 빠르게는 RATE_MAX(1.08배)까지만 끊김 없음.
  느리게는 끊기지 않지만 그만큼 늦게 끝남 → RATE_MIN(0.92배)까지만.
끄기: 환경변수 MYVOICE_RATE_MATCH=0, 연결 주소 ?rate=0 (비교 시험용)."""
from __future__ import annotations

import os

import numpy as np

KO_NORM = 5.90
EN_NORM = 3.93
RATE_MIN = float(os.getenv("MYVOICE_RATE_MIN", "0.92"))
RATE_MAX = float(os.getenv("MYVOICE_RATE_MAX", "1.08"))
PAUSE_S = 0.25          # 이보다 긴 쉼은 '말한 시간'에서 뺌
GEM_RATE = 3.3          # Gemini 동시통역 영어의 보통 빠르기 (12-07 실제 동시통역 40문장, 이 파일의 재는 법) — 낭독 영어보다 느림
PRIOR_S = 2.0           # 처음에는 Gemini 가 GEM_RATE 로 말한다고 보고, 실제로 들은 만큼 그쪽으로 옮겨 감
SMOOTH = 0.3            # 배율이 갑자기 바뀌면 들리므로 조각마다 이만큼만 다가감


def count_syllables(text: str, lang: str) -> int:
    from .prosody import count_syllables as cs
    return cs(text, lang)


def active_seconds(y: np.ndarray, sr: int, gap: float = PAUSE_S, top_db: float = 35.0, margin_db: float = 6.0) -> float:
    """실제로 말한 시간: 소리 구간을 이어 붙이되 gap 초 넘는 쉼은 뺌.
    소리 구간 = 가장 큰 소리보다 top_db 안쪽이면서 조용한 구간(하위 5%)보다 margin_db 넘게 큰 곳.
    12-08: 예전(librosa split, 가장 큰 소리 기준만)은 잡음 섞인 휴대폰 녹음에서 쉼·앞뒤 무음의 잡음까지 말로 세서
    한국어가 약 10% 느리게 재짐 (이현서 평온 녹음 5.53 음절/초 → 잡음 24 dB 섞으면 4.96). 지금은 5.64. 깨끗한 녹음은 그대로."""
    import librosa
    y = np.asarray(y, np.float32)
    hop = 256
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    if not len(rms) or rms.max() <= 0:
        return 0.0
    db = librosa.power_to_db(rms ** 2, ref=np.max, top_db=None)
    on = db > max(-top_db, float(np.percentile(db, 5)) + margin_db)
    edges = np.flatnonzero(np.diff(on.astype(int))) + 1
    if on[0]:
        edges = np.r_[0, edges]
    if on[-1]:
        edges = np.r_[edges, len(on)]
    iv = np.minimum(librosa.frames_to_samples(edges, hop_length=hop), len(y)).reshape(-1, 2)
    if len(iv) == 0:
        return 0.0
    tot, (s0, e0) = 0, iv[0]
    for s, e in iv[1:]:
        if (s - e0) / sr <= gap:
            e0 = e
        else:
            tot += e0 - s0
            s0, e0 = s, e
    return float(tot + e0 - s0) / sr


def rate_of(y: np.ndarray, sr: int, text: str, lang: str) -> float | None:
    a = active_seconds(y, sr)
    n = count_syllables(text, lang)
    return n / a if a > 0.5 and n >= 5 else None


_cache: dict = {}


def profile_ko_rate(name: str | None) -> float | None:
    """등록 녹음 중 '평온' 대본 낭독의 빠르기 (음절/초). 녹음이 없거나 못 재면 None. 녹음이 바뀌면 다시 잼.
    기본(시험용) 목소리는 한국어 대본을 읽은 녹음이 아니라서(영어 공개 자료) None → 빠르기 그대로."""
    if not name:
        return None
    import librosa

    from . import profile as prof
    if prof.is_preset(name):
        return None
    clips = sorted((prof.profile_dir(name) / "clips").glob("neutral*.wav"))
    key = (name, tuple((c.name, c.stat().st_mtime) for c in clips))
    if key in _cache:
        return _cache[key]
    from . import voice_learn as VL
    text = prof.ENROLL_SCRIPT["neutral"]["text"]
    ys = [librosa.load(c, sr=16000)[0] for c in clips]
    ys = [y for y in ys if not VL.enroll_problem(y, 16000)]     # 녹음 검사 탈락(12-05 test1 잡음 대비 7 dB 등)은 빼고 잼
    rs = [r for r in (rate_of(y, 16000, text, "ko") for y in ys) if r]
    v = float(np.median(rs)) if rs else None
    _cache[key] = v
    return v


def target_en_rate(ko_rate: float) -> float:
    return EN_NORM * ko_rate / KO_NORM


class RateMatcher:
    """Gemini 영어가 지금까지 얼마나 빨랐는지(자막 음절 / 실제로 말한 시간) 재서, 목표 빠르기로 가는 배율을 준다.
    배율 > 1 = 빠르게. 처음엔 GEM_RATE 로 PRIOR_S 초 들은 것처럼 시작해서 들을수록 실제 값으로 옮겨 감."""

    FRAME_S = 0.02
    LOUD_DB = -45.0

    def __init__(self, target: float, lo: float = RATE_MIN, hi: float = RATE_MAX):
        self.target, self.lo, self.hi = target, lo, hi
        self.syl = 0
        self._done = 0            # 다 끝난 낱말들의 음절 수
        self._tail = ""           # 아직 안 끝났을 수 있는 마지막 낱말 (자막이 낱말 중간에서 끊겨 오기도 함)
        self.act = 0.0
        self._gap = None          # 마지막 소리 뒤 지난 무음 (초). None = 아직 소리 없음
        self._rest = np.zeros(0, np.float32)
        self.f = 1.0

    def add_text(self, text: str) -> None:
        """자막 조각을 이어 붙여 낱말 단위로 셈 ('ti' + 'me' 를 2음절로 세지 않게)."""
        buf = self._tail + text
        cut = max(buf.rfind(" "), buf.rfind("\n"))
        if cut >= 0:
            self._done += count_syllables(buf[:cut], "en")
            buf = buf[cut + 1:]
        self._tail = buf
        self.syl = self._done + count_syllables(buf, "en")

    def add_audio(self, x: np.ndarray, sr: int) -> None:
        x = np.concatenate([self._rest, np.asarray(x, np.float32)])
        n = int(self.FRAME_S * sr)
        k = len(x) // n
        self._rest = x[k * n:]
        if not k:
            return
        fr = x[: k * n].reshape(k, n)
        loud = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9) > self.LOUD_DB
        for v in loud:
            if v:
                if self._gap is not None and self._gap <= PAUSE_S:
                    self.act += self._gap          # 짧은 쉼은 말한 시간에 넣음
                self.act += self.FRAME_S
                self._gap = 0.0
            elif self._gap is not None:
                self._gap += self.FRAME_S

    def gemini_rate(self) -> float:
        return (self.syl + GEM_RATE * PRIOR_S) / (self.act + PRIOR_S)

    def factor(self) -> float:
        want = min(self.hi, max(self.lo, self.target / self.gemini_rate()))
        self.f += SMOOTH * (want - self.f)
        return self.f


class Stretcher:
    """실시간 빠르기 바꾸기 (WSOLA: 소리 조각을 비슷한 모양끼리 겹쳐 이어서 높이는 그대로 두고 길이만 바꿈).
    push(x, rate) 마다 rate 를 바꿀 수 있다. rate > 1 = 빠르게(짧아짐).
    붙잡아 두는 소리 = 찾기 + 창 1.5개 ≈ 35 ms (창 20 ms · 찾기 ±5 ms). 12-07 처음 값(창 30 · 찾기 10 → 70 ms)은
    Gemini 소리가 뭉텅이로 오는 탓에 첫 소리가 약 0.1초 늦어 보였음."""

    def __init__(self, sr: int, win_s: float = 0.02, tol_s: float = 0.005):
        self.hs = int(win_s * sr) // 2          # 내보내는 간격 (창의 절반 → 50% 겹침)
        self.win = 2 * self.hs
        self.tol = int(tol_s * sr)
        self.w = np.hanning(self.win + 1)[:-1].astype(np.float32)   # 50% 겹치면 합이 1
        self.buf = np.zeros(0, np.float32)       # 아직 필요한 입력 (buf[0] = 입력의 off 번째 샘플)
        self.off = 0
        self.pos = 0.0                           # 다음 창을 가져올 입력 위치 (분석 위치)
        self.prev = None                         # 직전에 고른 조각의 입력 위치
        self.tail = np.zeros(self.hs, np.float32)

    def _seg(self, start: int) -> np.ndarray:
        a = start - self.off
        s = self.buf[max(a, 0): a + self.win]
        if a < 0:
            s = np.concatenate([np.zeros(-a, np.float32), s])
        if len(s) < self.win:
            s = np.concatenate([s, np.zeros(self.win - len(s), np.float32)])
        return s

    def _frame(self, rate: float) -> np.ndarray:
        p = int(round(self.pos))
        if self.prev is None:
            best = p
        else:
            nat = self._seg(self.prev + self.hs)            # 직전 조각이 자연스럽게 이어질 모양
            lo = max(p - self.tol, self.off)
            region = self.buf[lo - self.off: p + self.tol + self.win - self.off]
            if len(region) >= self.win:
                c = np.correlate(region, nat, "valid")
                e = np.cumsum(np.concatenate([[0.0], region.astype(np.float64) ** 2]))
                c = c / np.sqrt(e[self.win:] - e[:-self.win] + 1e-9)     # 크기가 아니라 모양이 닮은 곳
                best = lo + int(np.argmax(c))
            else:
                best = p
        self.prev = best
        out = self._seg(best) * self.w
        out[: self.hs] += self.tail
        self.tail = out[self.hs:].copy()
        self.pos += self.hs * rate
        return out[: self.hs]

    def _trim(self):
        keep = min(int(self.pos) - self.tol, (self.prev or 0) + self.hs) - self.off
        if keep > 0:
            self.buf = self.buf[keep:]
            self.off += keep

    def push(self, x: np.ndarray, rate: float = 1.0) -> np.ndarray:
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)])
        end = self.off + len(self.buf)
        outs = []
        while int(round(self.pos)) + self.tol + self.win <= end and (self.prev is None or self.prev + self.hs + self.win <= end):
            outs.append(self._frame(rate))
        self._trim()
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        """남은 입력을 다 내보내고 처음 상태로 (다음 말은 새로 시작)."""
        end = self.off + len(self.buf)
        outs = []
        while int(round(self.pos)) < end:
            outs.append(self._frame(1.0))
        outs.append(self.tail)
        y = np.concatenate(outs)
        self.buf = np.zeros(0, np.float32)
        self.off = 0
        self.pos = 0.0
        self.prev = None
        self.tail = np.zeros(self.hs, np.float32)
        return y
