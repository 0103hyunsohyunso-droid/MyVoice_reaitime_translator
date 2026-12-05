"""쓸수록 닮아 가는 내 목소리 — 녹음 품질 검사 · 깨끗한 내 목소리 모으기 · 쌓이면 자동 학습.

왜 (2026-12-04 실험, 실시간 변환·10문장·ECAPA 기준):
  - 깨끗한 한국어 1분으로 Seed-VC 를 학습하면 학습 없이 42.0% → 65.4% (10분 71.1%). 한국어만으로도 영어가 닮아짐
  - 앱 녹음은 너무 작게(말소리 −34 dBFS, 코퍼스 −18) 녹음돼서 그대로 학습하면 오히려 나빠짐 (15.7%)
    → 크기를 맞추면 30.3% 로 회복. 시끄러운 녹음(신호대잡음 6.6 dB)은 원본조차 −17%
  → 저장할 때 크기를 맞추고, 시끄러운 녹음은 받지 않는다. 학습 결과는 '더 나을 때만' 쓴다 (pipeline.vc_train)

1) 녹음 품질 (목소리 만들기 녹음 · 모은 목소리 공통)
   quality(y, sr) → 말소리 크기(dBFS) · 조용한 구간 크기 · 신호대잡음(dB)
   normalize(y)   → 말소리 크기를 TARGET_DB 로

2) 모으기 (앱 설정에서 동의한 사람만, /ws/live?learn=1)
   Collector: 마이크 소리를 받아 말 덩어리로 자르고(0.6초 쉬면 끊음) 조건에 맞는 것만 accept() 로 넘긴다
     - 이어폰 없이 쓰면 스피커의 '변환된 내 목소리'가 마이크로 들어가고, 그걸 내 목소리로 배우면 점점 망가진다.
       그래서 영어 소리와 마이크 소리의 크기 변화가 같이 오르내리는지(에코)를 재서
       섞이면 영어가 나오던 시간(+1.5초)은 버리고, 안 섞이면(이어폰·에코 제거) 그 시간에 한 말도 쓴다
       (예전엔 늘 버려서 말한 양의 약 1/3 만 모였다: 2026-12-04 시험 40문장 → 40.6초)
     - 길이 MIN_UTT_S~MAX_UTT_S, 신호대잡음 SNR_MIN dB 이상, 말소리 LEVEL_MIN dBFS 이상
   accept(): 화자 확인(등록 지문·평소 마이크 지문 중 가까운 쪽과 ECAPA 코사인, 덩어리 길이별 기준 0.45~0.55) → 크기 맞춰 저장
     profiles/<이름>/daily/<시각>.wav (16 kHz) · profiles/<이름>/learn.json (합계·상태)
   모은 목소리가 MILESTONES(기본 60·180·600초)를 넘을 때마다 백그라운드 학습 (python -m pipeline.vc_train)

3) 상태·지우기: status(이름), delete(이름)  ← 서버 /api/voice/learn
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import config

SR = 16000
TARGET_DB = -18.0                       # 크기 맞춤 목표 (말소리 상위 10% 프레임 기준 · 코퍼스 녹음 크기)
SNR_MIN = float(os.getenv("MYVOICE_LEARN_SNR", "15"))
LEVEL_MIN = -50.0
MIN_UTT_S, MAX_UTT_S = 1.0, 15.0
PAUSE_S = 0.6
SPK_MIN = float(os.getenv("MYVOICE_LEARN_SPK", "0.45"))   # 같은 사람 확인 기준 (1.5초 미만 덩어리)
# 덩어리가 길수록 지문이 정확해져서 다른 사람도 높게 나옴 → 길이별로 기준을 올림
# (목소리 은행 115명으로 맞춤: 다른 사람을 받는 비율 약 3% 이하, scripts/spk_calib.py)
SPK_BY_LEN = ((1.5, SPK_MIN), (3.5, SPK_MIN + 0.05), (1e9, SPK_MIN + 0.10))
SPK_DAILY_MIN = 5                       # 받아들인 덩어리가 이만큼 모이면 '평소 마이크 지문'도 같이 씀
MAX_TOTAL_S = 600.0                     # 이 이상은 모으지 않음 (10분이면 충분, 실험상 10분 71.1%)
MILESTONES = [float(x) for x in os.getenv("MYVOICE_LEARN_MILESTONES", "60,180,600").split(",")]
ENROLL_SNR_MIN = 12.0                   # 목소리 만들기 녹음은 이보다 시끄러우면 다시 녹음 요청

_lock = threading.Lock()
_spk_ref: dict = {}                      # 이름 → 등록 녹음 ECAPA 평균
_train_procs: dict = {}                  # 이름 → Popen (한 사람당 한 번에 하나)


# ---------- 1) 품질 ----------
def _frame_db(y: np.ndarray, sr: int = SR) -> np.ndarray:
    n, h = int(0.025 * sr), int(0.010 * sr)
    if len(y) < n:
        return np.array([-100.0])
    idx = np.arange(0, len(y) - n + 1, h)
    fr = np.stack([y[i:i + n] for i in idx])
    return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)


def quality(y: np.ndarray, sr: int = SR) -> dict:
    """말소리 크기 = 프레임 크기 상위 10%, 조용한 구간 = 하위 5%, 신호대잡음 = 둘의 차이 (dB)."""
    db = _frame_db(np.asarray(y, np.float32), sr)
    speech, floor = float(np.percentile(db, 90)), float(np.percentile(db, 5))
    return {"speech_db": round(speech, 1), "floor_db": round(floor, 1), "snr_db": round(speech - floor, 1)}


def normalize(y: np.ndarray, sr: int = SR, target_db: float = TARGET_DB) -> np.ndarray:
    g = 10 ** ((target_db - quality(y, sr)["speech_db"]) / 20)
    return np.clip(np.asarray(y, np.float32) * g, -0.99, 0.99)


def enroll_problem(y: np.ndarray, sr: int) -> str | None:
    """목소리 만들기 녹음이 쓸 만한지. 문제가 있으면 사용자에게 보여 줄 말."""
    q = quality(y, sr)
    if q["speech_db"] < LEVEL_MIN:
        return "목소리가 너무 작게 녹음됐어요. 휴대폰을 입에 조금 더 가까이 대고 다시 녹음해 주세요."
    if q["snr_db"] < ENROLL_SNR_MIN:
        return (f"주변 소리가 커서 내 목소리가 잘 안 들려요 (말소리가 주변보다 {q['snr_db']:.0f} dB 큼, "
                f"{ENROLL_SNR_MIN:.0f} dB 이상 필요). 조용한 곳에서 다시 녹음해 주세요.")
    return None


# ---------- 2) 모으기 ----------
ENV_S = 0.1                             # 에코 판단은 100 ms 단위 소리 크기로
LAGS = 16                               # 휴대폰 재생 → 마이크 → 서버까지 지연 후보 0~1.5초 (100 ms 간격)
OUT_LOUD_DB, OUT_QUIET_DB = -40.0, -60.0  # 영어가 '크게 나오는' / '안 나오는' 100 ms
LIFT_YES_DB = 6.0                       # 영어가 클 때 마이크의 조용한 순간이 이만큼 올라가면 섞임
LIFT_NO_DB = 3.0                        # 이보다 덜 올라가고 증거가 충분하면 안 섞임 (이어폰 · 에코 제거가 잘 됨)
ECHO_MIN_LOUD = 40                      # '안 섞임'이라고 하려면 영어가 크게 나온 100 ms 가 이만큼 (4초, 지난 연결 포함)
ECHO_CONN_LOUD = 15                     # 이번 연결에서 최소 이만큼 (1.5초) 봐야 이번 연결 판단을 믿음
TAIL_S = 1.5                            # 영어가 끝난 뒤에도 이만큼은 섞일 수 있음 (재생 지연)
NB = 90                                 # 마이크 크기 히스토그램 칸: −90 ~ 0 dB, 1 dB 간격


def _q(h: np.ndarray, q: float) -> np.ndarray:
    """지연별 히스토그램의 q 분위수 (dB)."""
    c = np.cumsum(h, axis=-1)
    tot = c[..., -1:]
    idx = np.argmax(c >= q * np.maximum(tot, 1e-9), axis=-1)
    return idx - 90.0


def _lift(hA: np.ndarray, hB: np.ndarray) -> float:
    """영어가 클 때(A)와 안 나올 때(B) 마이크 소리 하위 20% 크기 차이 (dB), 지연 중 최대.
    스피커 소리가 섞이면 내가 말을 쉬는 틈까지 채워져서 A 의 조용한 순간이 올라간다.
    내 말은 영어와 상관없이 틈이 있으니 안 섞이면 차이가 거의 없다."""
    ok = (hA.sum(-1) >= 10) & (hB.sum(-1) >= 30)
    if not ok.any():
        return float("nan")
    d = _q(hA, 0.2) - _q(hB, 0.2)
    return float(np.max(np.where(ok, d, -99)))


class Collector:
    """한 연결의 마이크 소리 → 깨끗한 말 덩어리 목록. 계산이 가벼워서 이벤트 루프에서 바로 돌린다.

    스피커 소리 섞임(에코) 판단: 서버가 보낸 영어가 크게 나올 때(0~1.5초 지연 감안) 마이크의 조용한 순간
    (하위 20% 크기)이 영어가 없을 때보다 올라가면 스피커 소리가 마이크로 들어오는 것 (_lift).
      - 섞임(yes)  → 영어가 나오던 시간(+1.5초)의 마이크 소리는 버림 (예전 방식)
      - 안 섞임(no) → 영어가 나오던 중에 한 말도 그대로 씀 (이어폰 · 휴대폰 에코 제거가 잘 되는 경우)
      - 모름        → 판단이 날 때까지 잠시 들고 있다가, 끝까지 모르면 버림
    판단 기록은 사람별로 남겨(profiles/<이름>/echo.json) 다음 연결에서 이어 쓴다 (짧게 끊어 써도 판단이 쌓이게).
    """

    FRAME = int(0.02 * SR)              # 20 ms

    def __init__(self, name: str | None = None):
        self.name = name
        self.buf = np.zeros(0, np.float32)
        self.cur: list[tuple[np.ndarray, bool]] = []   # 지금 말 덩어리: (20 ms 프레임, 영어가 나오던 시간인지)
        self.silent = 0                  # 말 덩어리 안에서 이어진 조용한 프레임 수
        self.recent_db: list[float] = []  # 최근 프레임 크기 (조용한 구간 추정용, 약 10초)
        self.ready: list[np.ndarray] = []
        self.pending: list[tuple[float, list[tuple[np.ndarray, bool]]]] = []
        self.emitted: list[tuple[float, float]] = []   # (시작, 끝) 서버 시각 — 시험용 기록
        self.now = 0.0
        # 에코 판단
        self.play_end = 0.0              # 휴대폰이 지금까지 받은 영어를 다 재생하는 시각 (추정)
        self.out_iv: list[list[float]] = []            # 영어가 나오는 구간들
        self.out_env: dict[int, float] = {}            # 100 ms 칸 번호 → 영어 소리 크기
        self.mic_acc: list[float] = []                 # 100 ms 를 채울 20 ms 프레임 에너지
        self.mic_t0: float | None = None
        self.cA, self.cB = np.zeros((LAGS, NB)), np.zeros((LAGS, NB))   # 이번 연결: 영어 클 때 / 안 나올 때 마이크 크기
        self.hA, self.hB = _echo_load(name)            # 지난 연결들 (조금씩 잊음)
        self.echo: str | None = None
        self._decide()

    # ----- 영어 소리 (서버가 휴대폰으로 보낸 것) -----
    def add_output(self, y: np.ndarray, sr: int, now: float) -> None:
        """보낸 영어 조각. 휴대폰은 받은 순서대로 이어서 재생한다고 보고 재생 시각을 추정."""
        start = max(now, self.play_end)
        dur = len(y) / sr
        self.play_end = start + dur
        hop = max(1, int(sr * ENV_S))
        for i in range(0, len(y), hop):
            f = y[i:i + hop]
            db = max(-80.0, 10 * np.log10(float(np.mean(f.astype(np.float64) ** 2)) + 1e-12))
            k = round((start + i / sr) / ENV_S)
            self.out_env[k] = max(self.out_env.get(k, -80.0), db)
        if np.abs(y).max() > 3e-3:                      # 소리가 있는 조각만 '영어가 나오는 구간'
            if self.out_iv and start <= self.out_iv[-1][1] + 0.05:
                self.out_iv[-1][1] = self.play_end
            else:
                self.out_iv.append([start, self.play_end])
            self.out_iv = self.out_iv[-20:]

    def _tainted(self, t: float) -> bool:
        return any(s <= t <= e + TAIL_S for s, e in self.out_iv)

    # ----- 에코 판단 -----
    def _pair(self, t: float, db: float) -> None:
        k = round(t / ENV_S)
        b = int(np.clip(db + 90, 0, NB - 1))
        for li in range(LAGS):
            x = self.out_env.get(k - li)
            if x is not None and x > OUT_LOUD_DB:
                self.cA[li, b] += 1
            elif x is None or x < OUT_QUIET_DB:
                self.cB[li, b] += 1
        if len(self.out_env) > 400:                     # 오래된 칸 정리 (40초)
            for kk in [kk for kk in self.out_env if kk < k - 300]:
                del self.out_env[kk]

    def _conn_ok(self) -> bool:
        """이번 연결에서 영어를 충분히 들었는데 섞인 흔적이 없음."""
        return self.cA.sum(-1).max() >= ECHO_CONN_LOUD and not (_lift(self.cA, self.cB) >= LIFT_YES_DB)

    def _decide(self) -> None:
        lc = _lift(self.cA, self.cB)
        tA, tB = self.cA + self.hA, self.cB + self.hB
        lt = _lift(tA, tB)
        if self.cA.sum(-1).max() >= ECHO_CONN_LOUD and lc >= LIFT_YES_DB:
            self.echo = "yes"
        elif tA.sum(-1).max() >= ECHO_MIN_LOUD and lt >= LIFT_YES_DB:
            self.echo = "yes"
        elif tA.sum(-1).max() >= ECHO_MIN_LOUD and lt < LIFT_NO_DB:
            self.echo = "no"

    def echo_info(self) -> dict:
        return {"echo": self.echo, "lift_conn_db": round(_lift(self.cA, self.cB), 1),
                "lift_all_db": round(_lift(self.cA + self.hA, self.cB + self.hB), 1),
                "loud_conn": int(self.cA.sum(-1).max()), "loud_all": int((self.cA + self.hA).sum(-1).max())}

    # ----- 말 덩어리 -----
    def _floor(self) -> float:
        return float(np.percentile(self.recent_db, 5)) if len(self.recent_db) > 50 else -60.0

    def _emit(self, frames: list[np.ndarray], t_end: float) -> None:
        y = np.concatenate(frames) if frames else np.zeros(0, np.float32)
        dur = len(y) / SR
        if MIN_UTT_S <= dur <= MAX_UTT_S + 0.1:      # 15초에서 끊긴 긴 말도 받음
            q = quality(y)
            snr = q["speech_db"] - self._floor()
            if snr >= SNR_MIN and q["speech_db"] >= LEVEL_MIN:
                self.ready.append(y)
                self.emitted.append((t_end - dur, t_end))

    def _resolve(self, fr: list[tuple[np.ndarray, bool]], t_end: float, final: bool = False) -> bool:
        """영어가 나오던 시간이 섞인 말 덩어리 처리. 처리했으면 True, 판단을 기다려야 하면 False."""
        if self.echo == "no" and self._conn_ok():
            self._emit([f for f, _ in fr], t_end)       # 안 섞임 → 통째로
            return True
        if self.echo == "yes" or final:                 # 섞임 (또는 끝까지 모름) → 영어 없던 부분만
            run: list[np.ndarray] = []
            for i, (f, bad) in enumerate(fr):
                if not bad:
                    run.append(f)
                if (bad or i == len(fr) - 1) and run:
                    self._emit(run, t_end - (len(fr) - 1 - i) * 0.02)
                    run = []
            return True
        return False

    def _close(self, t_end: float) -> None:
        if self.cur:
            n_sil = min(self.silent, len(self.cur))
            fr = self.cur[: len(self.cur) - n_sil] if n_sil else self.cur
            t_end -= n_sil * 0.02
            if fr:
                if not any(bad for _, bad in fr):
                    self._emit([f for f, _ in fr], t_end)
                elif not self._resolve(fr, t_end):
                    self.pending.append((t_end, fr))
        self.cur, self.silent = [], 0

    def feed(self, pcm16: bytes, now: float) -> list[np.ndarray]:
        x = np.frombuffer(pcm16, "<i2").astype(np.float32) / 32768
        self.buf = np.concatenate([self.buf, x])
        n = len(self.buf) // self.FRAME
        self.now = now
        for j in range(n):
            f, self.buf = self.buf[: self.FRAME], self.buf[self.FRAME:]
            t = now - (n - 1 - j) * 0.02                # 이 프레임이 서버에 온 시각 (대략)
            p = float(np.mean(f.astype(np.float64) ** 2))
            db = 10 * np.log10(p + 1e-12)
            self.recent_db = (self.recent_db + [db])[-500:]
            self.mic_acc.append(p)
            if len(self.mic_acc) == 5:                  # 100 ms 마다 에코 판단 갱신
                self._pair(t, max(-80.0, 10 * np.log10(np.mean(self.mic_acc) + 1e-12)))
                self.mic_acc = []
                self._decide()
                if self.pending:
                    keep = []
                    for te, fr in self.pending:
                        if not self._resolve(fr, te, final=t - te > 30):
                            keep.append((te, fr))
                    self.pending = keep
            bad = self._tainted(t)
            loud = db > max(self._floor() + 10, LEVEL_MIN)
            if loud:
                self.cur.append((f, bad))
                self.silent = 0
            elif self.cur:
                self.cur.append((f, bad))
                self.silent += 1
                if self.silent * 0.02 >= PAUSE_S:
                    self._close(t)
            if self.cur and len(self.cur) * 0.02 > MAX_UTT_S:
                self._close(t)
        out, self.ready = self.ready, []
        return out

    def finish(self) -> list[np.ndarray]:
        """연결 끝: 들고 있던 말 덩어리 정리 + 에코 판단 기록 저장."""
        self._close(self.now)
        for te, fr in self.pending:
            self._resolve(fr, te, final=True)
        self.pending = []
        _echo_save(self.name, self.cA + self.hA, self.cB + self.hB)
        out, self.ready = self.ready, []
        return out


ECHO_DECAY = 0.7                        # 연결이 바뀔 때마다 지난 기록의 무게를 이만큼으로 (환경이 바뀔 수 있으니)


def _echo_path(name: str | None) -> Path | None:
    if not name:
        return None
    from . import profile as prof
    return prof.profile_dir(name) / "echo.json"


def _echo_load(name: str | None) -> tuple[np.ndarray, np.ndarray]:
    p = _echo_path(name)
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        if time.time() - j["at"] > 24 * 3600:           # 하루 지난 판단은 버림 (이어폰을 바꿨을 수도)
            raise ValueError
        return np.array(j["A"]) * ECHO_DECAY, np.array(j["B"]) * ECHO_DECAY
    except Exception:
        return np.zeros((LAGS, NB)), np.zeros((LAGS, NB))


def _echo_save(name: str | None, hA: np.ndarray, hB: np.ndarray) -> None:
    p = _echo_path(name)
    if p is None or not p.parent.exists():
        return
    try:
        p.write_text(json.dumps({"A": hA.round(2).tolist(), "B": hB.round(2).tolist(), "at": time.time()}),
                     encoding="utf-8")
    except Exception as e:
        print(f"[learn] 에코 기록 저장 실패: {e!r}", flush=True)


def _paths(name: str) -> tuple[Path, Path]:
    from . import profile as prof
    d = prof.profile_dir(name)
    return d, d / "learn.json"


def _read(name: str) -> dict:
    _, j = _paths(name)
    try:
        return json.loads(j.read_text(encoding="utf-8"))
    except Exception:
        return {"seconds": 0.0, "clips": 0, "trained_s": 0.0, "status": "idle"}


def _write(name: str, st: dict) -> None:
    d, j = _paths(name)
    d.mkdir(parents=True, exist_ok=True)
    st["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = j.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(j)


def _spk_th(sec: float) -> float:
    return next(th for lim, th in SPK_BY_LEN if sec < lim)


def _speaker_ok(name: str, y: np.ndarray) -> tuple[bool, float | None, np.ndarray | None]:
    """등록 녹음과 같은 사람인지 (ECAPA). speechbrain 이 없으면 확인을 건너뛴다.

    등록 지문(목소리 만들기 녹음)과 '평소 마이크 지문'(지금까지 받아들인 덩어리 평균) 중 가까운 쪽으로 판단.
    목소리 만들기(에코 제거 꺼짐)와 동시통역(에코 제거 켜짐)은 같은 휴대폰이라도 소리가 달라서
    등록 지문만 쓰면 본인을 버리는 일이 많다 (다른 녹음 환경 흉내: 33% → 19%, scripts/spk_stream_sim.py)."""
    try:
        from .speaker_verify import emb_ecapa
    except Exception:
        return True, None, None
    try:
        d, _ = _paths(name)
        clips = sorted((d / "clips").glob("*.wav"))
        key = (name, max((c.stat().st_mtime for c in clips), default=0))
        if _spk_ref.get(name, (None,))[0] != key:
            import librosa
            embs = [emb_ecapa(librosa.load(c, sr=SR)[0]) for c in clips]
            if not embs:
                return True, None, None
            m = np.mean(embs, 0)
            _spk_ref[name] = (key, m / np.linalg.norm(m))
        e = emb_ecapa(y)
        e = e / (np.linalg.norm(e) + 1e-9)
        cos = float(e @ _spk_ref[name][1])
        f = d / "daily_emb.npy"
        if f.exists():
            daily = np.load(f)
            if len(daily) >= SPK_DAILY_MIN:
                m = daily.mean(0)
                cos = max(cos, float(e @ (m / np.linalg.norm(m))))
        return cos >= _spk_th(len(y) / SR), round(cos, 3), e
    except Exception as ex:
        print(f"[learn] 화자 확인 생략: {ex!r}", flush=True)
        return True, None, None


def accept(name: str, y: np.ndarray) -> None:
    """(스레드에서) 말 덩어리 하나: 화자 확인 → 크기 맞춰 저장 → 합계 갱신 → 필요하면 학습 시작."""
    import soundfile as sf
    ok, cos, emb = _speaker_ok(name, y)
    if not ok:
        print(f"[learn] '{name}' 다른 사람 목소리로 보여 버림 (코사인 {cos}, {len(y) / SR:.1f}초 기준 {_spk_th(len(y) / SR)})",
              flush=True)
        return
    with _lock:
        st = _read(name)
        if st["seconds"] >= MAX_TOTAL_S:
            return
        d, _ = _paths(name)
        (d / "daily").mkdir(parents=True, exist_ok=True)
        p = d / "daily" / f"{time.strftime('%Y%m%d-%H%M%S')}-{st['clips']:04d}.wav"
        sf.write(p, normalize(y), SR)
        if emb is not None:                              # 평소 마이크 지문용
            f = d / "daily_emb.npy"
            np.save(f, np.vstack([np.load(f), emb[None]]) if f.exists() else emb[None])
        st["seconds"] = round(st["seconds"] + len(y) / SR, 1)
        st["clips"] += 1
        _write(name, st)
        print(f"[learn] '{name}' 모은 목소리 +{len(y) / SR:.1f}초 → {st['seconds']:.0f}초 (화자 코사인 {cos})", flush=True)
        _maybe_train(name, st)


def _next_milestone(st: dict) -> float | None:
    return next((m for m in MILESTONES if m > st.get("trained_s", 0.0)), None)


def _maybe_train(name: str, st: dict) -> None:
    m = _next_milestone(st)
    if m is None or st["seconds"] < m:
        return
    pr = _train_procs.get(name)
    if pr is not None and pr.poll() is None:
        return                                            # 이미 학습 중 (또는 등록 녹음 참조 조절 중 → 다음 녹음 때 다시 확인)
    log = _spawn(name)
    st["status"] = "training"
    st["training_on_s"] = st["seconds"]
    _write(name, st)
    print(f"[learn] '{name}' 모은 목소리 {st['seconds']:.0f}초 → 백그라운드 학습 시작 (기록: {log.name})", flush=True)


def _spawn(name: str, *extra: str) -> Path:
    """python -m pipeline.vc_train 을 백그라운드로 (한 사람당 한 번에 하나: _train_procs)."""
    log = config.ROOT / "logs" / f"vc_train_{_paths(name)[0].name}.log"
    log.parent.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(config.ROOT))
    _train_procs[name] = subprocess.Popen(
        [sys.executable, "-m", "pipeline.vc_train", "--profile", name, *extra],
        cwd=str(config.ROOT), env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT)
    return log


def start_enroll_tune(name: str) -> bool:
    """'목소리 만들기' 직후: 등록 녹음만으로 참조 조절 (vc_train --mode enroll, 4090 에서 약 1~2분).
    모은 목소리로 학습한 설정(voice.json)이 있으면 앱은 그쪽을 쓰지만, 그걸 지우면 이 값으로 돌아온다.
    끄기: MYVOICE_ENROLL_TUNE=0. 이미 그 사람 학습이 돌고 있으면 건너뜀."""
    if os.getenv("MYVOICE_ENROLL_TUNE", "1") == "0":
        return False
    pr = _train_procs.get(name)
    if pr is not None and pr.poll() is None:
        print(f"[learn] '{name}' 학습 중이라 등록 녹음 참조 조절은 건너뜀", flush=True)
        return False
    with _lock:                                    # 앱이 바로 '맞추는 중'을 보게 (학습 프로세스가 켜지기 전부터)
        st = _read(name)
        st["enroll_tune"] = {"status": "queued", "started": time.time(), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write(name, st)
    log = _spawn(name, "--mode", "enroll")
    print(f"[learn] '{name}' 등록 녹음으로 참조 조절 시작 (기록: {log.name})", flush=True)
    return True


# 등록 녹음 참조 조절(목소리 맞추기)에 걸리는 시간: 12-05 세 사람 187~205초 + 학습 프로세스 켜기 약 30초
TUNE_EXPECT_S = 240
TUNE_STALE_S = 15 * 60                             # 이보다 오래 '맞추는 중'이면 멈춘 걸로 봄 (서버를 다시 켠 경우 등)


def tune_state(name: str) -> dict:
    """'목소리 만들기' 뒤 실시간 목소리 맞추기 상태. ready=False 면 아직 맞추는 중 → 앱이 통역을 막고 기다리게 한다
    (12-06 사용자: 다 맞추기 전에 쓰면 남 목소리 수준이라 처음 써 본 사람은 '엄청 못한다'고 느낌).
    맞추기를 안 했거나(예전 프로필·기본 목소리·GPU 없음) 끝났거나(조절 적용·그대로·실패) 멈췄으면 ready=True."""
    t = _read(name).get("enroll_tune") or {}
    s = t.get("status")
    if s not in ("queued", "tuning"):
        return {"ready": True, "status": s or "none"}
    started = t.get("started")
    if started is None:                            # 예전 형식: 시각 글자만 있음
        try:
            started = time.mktime(time.strptime(t.get("at", ""), "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            started = 0.0
    el = time.time() - started
    pr = _train_procs.get(name)
    if (pr is not None and pr.poll() is not None) or el > TUNE_STALE_S:
        return {"ready": True, "status": "stopped"}  # 결과를 못 남기고 끝남 → 맞추기 전 목소리로 쓰게
    return {"ready": False, "status": s, "elapsed_s": round(el), "expected_s": TUNE_EXPECT_S,
            "left_s": max(10, round(TUNE_EXPECT_S - el))}


# ---------- 3) 상태·지우기 ----------
def status(name: str) -> dict:
    st = _read(name)
    pr = _train_procs.get(name)
    if st.get("status") == "training" and (pr is None or pr.poll() is not None):
        st["status"] = "stopped"                           # 학습 프로세스가 결과를 못 남기고 끝남 (다음에 다시 시도)
    m = _next_milestone(st)
    return {"seconds": st.get("seconds", 0.0), "clips": st.get("clips", 0), "status": st.get("status", "idle"),
            "next_s": m, "trained_s": st.get("trained_s", 0.0), "last": st.get("last"), "updated": st.get("updated"),
            "enroll_tune": st.get("enroll_tune"),
            "max_s": MAX_TOTAL_S}


def delete(name: str) -> dict:
    """모은 목소리 · 학습한 모델 지우기 (등록 녹음과 목소리 프로필은 그대로)."""
    import shutil
    pr = _train_procs.pop(name, None)
    if pr is not None and pr.poll() is None:
        pr.terminate()
    with _lock:
        d, j = _paths(name)
        for sub in ("daily", "seedvc"):
            shutil.rmtree(d / sub, ignore_errors=True)
        for f in (j, d / "voice.json", d / "daily_emb.npy", d / "echo.json"):
            f.unlink(missing_ok=True)
    return {"ok": True}
