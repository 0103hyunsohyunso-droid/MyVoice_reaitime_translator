"""실시간 목소리 변환 시험 (Pod GPU): Gemini 영어 음성을 '흘러 들어오는 것처럼' 조각 단위로 내 목소리로 바꾸기.

입력: out/s2st/gemini_live/T1_00x.wav (Gemini Live 가 만든 영어, 24 kHz) + 그때 잰 timings.json
출력: out/s2st/<이름>/T1_00x.wav (22.05 kHz) + timings.json  →  Mac 에서 python scripts/eval_s2st.py 로 채점

지연 계산 (시뮬레이션, 네트워크 왕복은 아직 빠짐 → 서버 붙인 뒤 실측):
  · Gemini 소리는 첫 조각 도착 시각(first_chunk_s)부터 실시간 속도로 들어온다고 본다
  · 조각 k 는 입력이 다 들어오고 + 앞 조각 계산이 끝나면 계산 시작 → 실제로 잰 계산 시간만큼 뒤에 출력
  · 출력은 이어서 재생. 휴대폰 재생기처럼 첫 조각은 JITTER_S(0.05초) 여유를 두고 시작하고,
    앞 조각이 끝나기 전에 다음 조각이 안 오면 '끊김'으로 셈
  · 말 끝 → 첫 소리 = 내 목소리 첫 소리가 나는 시각 − 한국어 말이 끝난 시각 (음수 = 말하는 중에 시작)

실행 (Pod):  /root/live_venv/bin/python scripts/vc_stream_bench.py --grid 0.18:10 0.18:6 0.3:10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import config
from pipeline import s2st_eval as S
from pipeline.vc_stream import SEEDVC_DIR, StreamVC, VCParams

FEED_S = 0.1          # Gemini 가 보내는 조각 크기 비슷하게 100 ms 씩 넣음
JITTER_S = 0.05       # 재생기가 첫 조각을 받고 이만큼 기다렸다 시작 (계산 시간 흔들림 흡수)


def run_one(vc: StreamVC, y_in: np.ndarray, sr_in: int):
    vc.torch.manual_seed(0)       # 변환은 무작위 잡음에서 시작 → 설정끼리 같은 잡음으로 비교 (짝지은 비교)
    vc.reset()
    outs = []
    n = int(FEED_S * sr_in)
    for i in range(0, len(y_in), n):
        outs.append(vc.push(y_in[i:i + n], sr_in))
    outs.append(vc.flush())
    return np.concatenate(outs), list(vc.proc_ms)


def simulate(proc_ms: list[float], block_s: float, t_first: float, y_out: np.ndarray, sr: int):
    """조각별 계산 시간으로 '언제 소리가 나는지' 계산. → (첫 소리 시각, 끊김 횟수)"""
    play_prev_end, finish_prev = None, 0.0
    play = []
    s0, s1 = S.speech_bounds(y_out, sr) if np.abs(y_out).max() > 0 else (0.0, 0.0)
    gaps = 0
    for k, ms in enumerate(proc_ms):
        ready = t_first + (k + 1) * block_s               # 이 조각의 입력이 다 들어온 시각
        finish = max(ready, finish_prev) + ms / 1000      # 계산 끝 = 내보낼 수 있는 시각
        if play_prev_end is None or finish > play_prev_end + 1e-4:
            if play_prev_end is not None and s0 <= k * block_s <= s1:
                gaps += 1                                 # 말소리 구간에서 다음 조각이 늦게 옴 → 끊김
            start_play = finish + JITTER_S                # 처음(또는 끊긴 뒤)엔 여유를 두고 다시 시작
        else:
            start_play = play_prev_end
        play.append(start_play)
        play_prev_end, finish_prev = start_play + block_s, finish
    m = int(s0 * sr)
    k = min(m // int(round(block_s * sr)), len(play) - 1)
    t_sound = play[k] + (m - k * int(round(block_s * sr))) / sr
    return t_sound, gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run = SEEDVC_DIR / "runs" / "myvoice_1000"
    ap.add_argument("--ckpt", default=str(run / "ft_model.pth"))
    ap.add_argument("--cfg", default=str(run / "config_dit_mel_seed_uvit_xlsr_tiny.yml"))
    ap.add_argument("--ref", default=str(config.ROOT / "data/corpus/hyunseo/wavs/C3_001.wav"),
                    help="내 목소리 참조 (오프라인 B 실험과 같은 끊김 없는 영어 녹음)")
    ap.add_argument("--src", default="gemini_live")
    ap.add_argument("--grid", nargs="+", default=["0.18:10"], help="조각길이:반복횟수 여러 개 (예: 0.18:10 0.3:6)")
    ap.add_argument("--combo_ref", type=float, default=0,
                    help="0이 아니면 끊김 없는 내 영어 녹음을 이만큼(초) 이어 붙여 참조로 씀")
    ap.add_argument("--gain", type=float, default=1.0, help="출력 크기 배율 (1이 아니면 보코더 클리핑 해제)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tag", default="", help="출력 폴더 이름 끝에 붙일 말 (예: base = 기본 가중치 시험)")
    ap.add_argument("--tune", default=None, help="참조 조절값 파일 (pipeline.ref_tune.save 로 만든 .pt). 참조 음성이 같아야 함")
    a = ap.parse_args()

    root = config.ROOT / "out" / "s2st"
    src = root / a.src
    tim_src = json.loads((src / "timings.json").read_text(encoding="utf-8"))
    ids = [i for i in sorted(tim_src) if (src / f"{i}.wav").exists() and (not a.only or i in a.only)]

    models = None
    ref = a.ref
    if a.combo_ref:                                      # 끊김 없는 내 영어 녹음 여러 개를 이어 긴 참조 만들기
        from pipeline.corpus import corpus_dir, is_fluent, pick_refs
        paths = pick_refs(corpus_dir("hyunseo"), a.combo_ref, langs=("en",), keep=is_fluent)
        gap = np.zeros(int(0.15 * 22050), np.float32)
        import librosa
        ys = [np.concatenate([librosa.load(p_, sr=22050)[0], gap]) for p_ in paths]
        ref = str(root / f"_ref_combo_{int(a.combo_ref)}s.wav")
        sf.write(ref, np.concatenate(ys), 22050)
        print(f"참조: {len(paths)}개 이어 붙임 → {sum(len(y) for y in ys) / 22050:.1f}초", flush=True)

    for g in a.grid:
        f = g.split(":")
        block_s, steps = float(f[0]), int(f[1])
        prompt = float(f[2]) if len(f) > 2 else 3.0          # 참조 음성을 몇 초까지 쓸지 (실시간 GUI 기본 3초)
        ctx = float(f[3]) if len(f) > 3 else 0.5             # 변환(DiT)에 넣는 앞쪽 문맥
        ce = float(f[4]) if len(f) > 4 else max(2.5, ctx)    # 발음 인식(XLSR)에 넣는 앞쪽 문맥 (ctx 이상)
        p = VCParams(block_time=block_s, diffusion_steps=steps, max_prompt_length=prompt, extra_time=ctx,
                     extra_time_ce=ce, out_gain=a.gain)
        vc = StreamVC(a.ckpt, a.cfg, ref, params=p, models=models)
        models = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        if a.tune:
            from pipeline import ref_tune
            if not ref_tune.load(vc, a.tune, ref):
                raise SystemExit(f"참조 조절값을 못 썼어요: {a.tune}")
        warm, sr_w = sf.read(src / f"{ids[0]}.wav", dtype="float32")
        run_one(vc, warm[: sr_w * 2], sr_w)                   # GPU 데우기 (첫 계산은 느림)

        name = f"b_live_vc_b{int(round(block_s * 1000))}_s{steps}"
        if len(f) > 2 or a.combo_ref or a.gain != 1.0:
            name += f"_p{prompt:g}_c{ctx:g}" + (f"_ce{ce:g}" if len(f) > 4 else "") + \
                (f"_r{int(a.combo_ref)}" if a.combo_ref else "")
            name += f"_g{a.gain:g}" if a.gain != 1.0 else ""
        name += f"_{a.tag}" if a.tag else ""
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        tim, all_ms, added, gaps_all = {}, [], [], 0
        for i in ids:
            y, sr_in = sf.read(src / f"{i}.wav", dtype="float32")
            t = tim_src[i]
            y_out, ms = run_one(vc, y, sr_in)
            sf.write(out / f"{i}.wav", y_out, vc.sr)
            speech_ms = [m for m in ms if m > 5]             # 무음 조각(변환 생략)은 빼고 통계
            all_ms += speech_ms
            t_sound, gaps = simulate(ms, vc.block / vc.sr, t["first_chunk_s"], y_out, vc.sr)
            gaps_all += gaps
            s0, s1 = t["speech_in_s"]
            t_g = t["first_chunk_s"] + t["lead_silence_s"]   # Gemini 그대로일 때 첫 소리
            added.append(t_sound - t_g)
            tim[i] = {
                "lag_start_ms": round((t_sound - s0) * 1000), "lag_end_ms": round((t_sound - s1) * 1000),
                "vc_added_ms": round((t_sound - t_g) * 1000), "vc_gaps": gaps,
                "vc_proc_ms_mean": round(float(np.mean(speech_ms)), 1) if speech_ms else None,
                "vc_proc_ms_max": round(float(np.max(speech_ms)), 1) if speech_ms else None,
                "speech_in_s": t["speech_in_s"], "model": t.get("model"), "voice": t.get("voice"),
                "vc": f"seed-vc xlsr-tiny ft · 실시간 조각 {block_s}s · 반복 {steps}",
                "text_in": t.get("text_in"), "text_out": t.get("text_out"),
            }
            print(f"{i} 말 끝→첫 소리 {tim[i]['lag_end_ms']:+d} ms (변환이 더한 지연 {tim[i]['vc_added_ms']} ms)"
                  f" · 조각 계산 평균 {tim[i]['vc_proc_ms_mean']} ms · 끊김 {gaps}", flush=True)
        (out / "timings.json").write_text(json.dumps(tim, ensure_ascii=False, indent=1), encoding="utf-8")
        ms = np.array(all_ms)
        print(f"== {name}: 조각 {block_s*1000:.0f} ms 를 평균 {ms.mean():.0f} ms · 95% {np.percentile(ms, 95):.0f} ms"
              f" · 최대 {ms.max():.0f} ms 에 변환 (실시간 배율 {ms.mean() / (block_s * 1000):.2f}, 1보다 작아야 실시간)"
              f" · 변환이 더한 지연 평균 {np.mean(added) * 1000:.0f} ms · 끊김 {gaps_all}회"
              f" · 성공 {sum(v['lag_end_ms'] < 0 for v in tim.values())}/{len(tim)}", flush=True)


if __name__ == "__main__":
    main()
