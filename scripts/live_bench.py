"""실시간 번역기 끝-끝 실측: 이 Mac → RunPod 서버(/ws/live) → Gemini Live → 내 목소리 변환 → 이 Mac.

내 한국어 T 녹음 10개를 '진짜 마이크처럼' 흘려 보내고, 돌아오는 내 목소리 영어가 언제 들리는지 잰다.
  · 마이크 흉내: 40 ms 조각을, 그 40 ms 가 다 녹음된 시각에 보낸다 (실제 마이크와 같은 조건)
  · 재생 흉내: 받은 조각을 순서대로 이어 재생. 처음(또는 끊긴 뒤)엔 JITTER_S 만큼 기다렸다 시작
  · 말 끝 → 첫 소리 = 내 목소리 영어 첫 소리가 나는 시각 − 한국어 말이 끝난 시각 (음수 = 말하는 중에 시작 = 성공)
  · 포함: 한국↔유럽 Pod 왕복, Pod↔구글 왕복, Gemini 통역, 목소리 변환 계산 전부
  · 빠짐: 휴대폰 마이크·스피커 장치 자체 지연(보통 수십 ms), 연결을 여는 시간(앱은 미리 열어 둠)

실행 (Mac):
  .venv/bin/python scripts/live_bench.py --url wss://<pod-id>-8000.proxy.runpod.net/ws/live
  .venv/bin/python scripts/live_bench.py --url ... --reps 10        # 10문장 × 10번 = n=100 성공률
  .venv/bin/python scripts/live_bench.py --url ... --reps 2 --out out/s2st/_live_jitter   # 끊김·재생 대기 분석만
결과: out/s2st/b_live_real/T1_00x.wav (1회차 소리) + timings.json + reps.json  →  python scripts/eval_s2st.py
      reps.json 의 frames = 조각마다 [도착 시각, 길이(초), 앞 50ms 소리 여부, 끝 50ms 소리 여부]
      cuts = 재생 대기(지터 버퍼)별 [소리 나던 도중에 멈춘 횟수, 멈춘 시간 합(초)]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import audio, config
from pipeline import s2st_eval as S

IN_SR = 16000
FRAME_S = 0.04
JITTER_S = 0.15                            # 앱(app/mobile/js/audio.js PcmPlayer)과 같은 재생 대기 (12-08 0.1 → 0.15). 12-04 n=100 측정 때는 0.05
JITTERS = (0.05, 0.1, 0.15, 0.2, 0.3)     # 끊김 분석용 재생 대기 후보 (초)


def pcm16(y: np.ndarray) -> bytes:
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


async def one(url: str, y16: np.ndarray, tail_s: float):
    import websockets
    t_conn = time.monotonic()
    async with websockets.connect(url, max_size=None, open_timeout=60, ping_interval=None) as ws:
        sr_out = None
        while sr_out is None:                       # 서버가 Gemini 연결 + 변환 준비를 마칠 때까지
            m = json.loads(await asyncio.wait_for(ws.recv(), 60))
            if m["type"] == "ready":
                sr_out = m["sr"]
            elif m["type"] == "error":
                raise RuntimeError(m["message"])
        connect_ms = round((time.monotonic() - t_conn) * 1000)

        frames, ko, en, errs = [], [], [], []       # frames: (도착 시각, 소리)
        t0 = time.monotonic()                       # 이 순간 = 한국어 녹음 0초 (마이크 켠 순간)

        async def recv():
            async for m in ws:
                t = time.monotonic() - t0
                if isinstance(m, bytes):
                    frames.append((t, np.frombuffer(m, "<i2").astype(np.float32) / 32768))
                else:
                    d = json.loads(m)
                    {"ko": ko, "en": en, "error": errs}.get(d["type"], []).append(d.get("text") or d.get("message"))

        rt = asyncio.create_task(recv())
        n = int(FRAME_S * IN_SR)
        total = len(y16) + int(tail_s * IN_SR)
        for i in range(0, total, n):
            await asyncio.sleep(max(0.0, t0 + (i + n) / IN_SR - time.monotonic()))   # 40 ms 가 다 녹음될 때까지
            piece = y16[i:i + n] if i < len(y16) else np.zeros(0, np.float32)
            piece = np.concatenate([piece, np.zeros(n - len(piece), np.float32)])
            await ws.send(pcm16(piece))
        await asyncio.sleep(0.5)          # 무음 꼬리까지 보냈으니 그냥 닫는다 (stop 은 서버가 무음을 더 보내게 함)
        rt.cancel()
    return frames, sr_out, "".join(ko).strip(), "".join(en).strip(), connect_ms, errs


def cuts(arr, jitter):
    """조각 (도착 시각, 길이초, 앞부분이 소리인지, 끝부분이 소리인지) 목록 → 소리 나던 도중에 멈춘 횟수와 멈춘 시간 합(초).
    재생기는 처음(또는 멈춘 뒤)엔 jitter 만큼 기다렸다가 이어 재생한다 (앱의 PcmPlayer 와 같음)."""
    t_next, n, stall, prev_loud = None, 0, 0.0, False
    for t_arr, dur, loud_head, loud_tail in arr:
        if t_next is None or t_arr > t_next:
            if t_next is not None and prev_loud and loud_head:
                n += 1
                stall += t_arr + jitter - t_next
            t_next = t_arr + jitter
        t_next += dur
        prev_loud = loud_tail
    return n, round(stall, 3)


def frame_info(frames, sr, edge_s=0.05, thr=3e-3):
    e = int(edge_s * sr)
    return [[round(t, 3), round(len(f) / sr, 4), bool(np.abs(f[:e]).max(initial=0) > thr),
             bool(np.abs(f[-e:]).max(initial=0) > thr)] for t, f in frames]


def playback(frames, sr):
    """도착한 조각들을 재생기처럼 이어 붙여 '언제 첫 소리가 나는지' + 끊김 횟수."""
    if not frames:
        return None, None, 0
    y = np.concatenate([f for _, f in frames])
    if np.abs(y).max() < 1e-3:
        return y, None, 0
    s0, s1 = S.speech_bounds(y, sr)
    m0, m1 = int(s0 * sr), int(s1 * sr)
    t_next, pos, t_sound, gaps = None, 0, None, 0
    for t_arr, f in frames:
        if t_next is None or t_arr > t_next:        # 처음이거나 앞 조각이 다 끝났는데 다음이 늦게 옴
            if t_next is not None and m0 <= pos <= m1:
                gaps += 1
            t_next = t_arr + JITTER_S
        if t_sound is None and pos <= m0 < pos + len(f):
            t_sound = t_next + (m0 - pos) / sr
        t_next += len(f) / sr
        pos += len(f)
    return y, t_sound, gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--real_dir", default=str(config.ROOT / "eval_real"))
    ap.add_argument("--out", default=str(config.ROOT / "out" / "s2st" / "b_live_real"))
    ap.add_argument("--tail_s", type=float, default=7.0)
    ap.add_argument("--tail_s_rep", type=float, default=3.5, help="2회차부터의 꼬리 무음 (첫 소리 측정에는 충분)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--lead_s", type=float, default=0.0, help="녹음 앞에 붙일 무음(초). 버튼 누르고 잠시 뒤 말하는 실제 상황 흉내")
    ap.add_argument("--query", default="", help="연결 주소 뒤에 붙일 옵션 (예: gate=1)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [it for it in S.ko_items() if not a.only or it["id"] in a.only]
    tim, reps = {}, []
    for r in range(a.reps):
        for it in items:
            y = audio.load(Path(a.real_dir) / f"{it['id']}.wav", sr=IN_SR)
            y = np.concatenate([np.zeros(int(a.lead_s * IN_SR), np.float32), y.astype(np.float32)])
            s0, s1 = S.speech_bounds(y, IN_SR)
            # 1회차는 영어를 끝까지 받아 채점용으로 저장, 2회차부터는 첫 소리만 보면 되므로 꼬리를 짧게
            tail = a.tail_s if r == 0 else a.tail_s_rep
            try:
                url = a.url + (("&" if "?" in a.url else "?") + a.query if a.query else "")
                frames, sr, ko, en, connect_ms, errs = asyncio.run(one(url, y, tail))
            except Exception as e:
                print(f"{it['id']} #{r + 1} 실패: {e!r}", flush=True)
                reps.append({"id": it["id"], "rep": r + 1, "error": repr(e)})
                continue
            y_out, t_sound, gaps = playback(frames, sr)
            arr = frame_info(frames, sr) if frames else []
            rec = {"id": it["id"], "rep": r + 1, "connect_ms": connect_ms, "gaps": gaps,
                   "cuts": {str(j): cuts(arr, j) for j in JITTERS},
                   "n_frames": len(frames), "text_in": ko, "text_out": en, "errors": errs,
                   "speech_in_s": [round(s0, 3), round(s1, 3)], "frames": arr}
            if t_sound is not None:
                rec.update(lag_start_ms=round((t_sound - s0) * 1000), lag_end_ms=round((t_sound - s1) * 1000),
                           first_frame_s=round(frames[0][0], 3))
            reps.append(rec)
            if r == 0 and y_out is not None:
                sf.write(out / f"{it['id']}.wav", y_out, sr)
                tim[it["id"]] = {k: v for k, v in rec.items() if k not in ("rep", "frames")} | {
                    "model": "gemini-4-live-translate", "voice": "replicate", "vc": "seed-vc 실시간 (서버)"}
            le = rec.get("lag_end_ms")
            print(f"{it['id']} #{r + 1} 말 끝→첫 소리 {'없음' if le is None else f'{le:+d} ms'} · 끊김 {gaps}"
                  f" (소리 도중 멈춤 {rec['cuts'][str(JITTER_S)][0]})"
                  f" | {ko} → {en}", flush=True)
            (out / "timings.json").write_text(json.dumps(tim, ensure_ascii=False, indent=1), encoding="utf-8")
            (out / "reps.json").write_text(json.dumps(reps, ensure_ascii=False, indent=1), encoding="utf-8")

    ok = [x for x in reps if x.get("lag_end_ms") is not None]
    le = np.array([x["lag_end_ms"] for x in ok])
    if len(le):
        print(f"== 실측 {len(reps)}회 중 소리 나옴 {len(ok)} · 성공(말 끝나기 전에 시작) {(le < 0).sum()}/{len(reps)}"
              f" = {(le < 0).sum() / len(reps) * 100:.0f}% · 말 끝→첫 소리 중앙값 {np.median(le):+.0f} ms"
              f" · 끊김 있었던 회 {sum(x['gaps'] > 0 for x in ok)}", flush=True)
        for j in JITTERS:
            c = [x["cuts"][str(j)] for x in ok if "cuts" in x]
            print(f"   재생 대기 {j * 1000:.0f} ms 라면: 소리 나던 도중에 멈춘 회 {sum(n > 0 for n, _ in c)}/{len(c)}"
                  f" · 멈춘 시간 합 {sum(t for _, t in c):.2f}초", flush=True)


if __name__ == "__main__":
    main()
