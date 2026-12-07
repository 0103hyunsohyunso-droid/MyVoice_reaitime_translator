"""내 목소리·엄마 목소리로 '지금 앱' vs '다른 기본 모델' 들어 보기 (12-06, Pod GPU, 사람마다 약 4분).

  python scripts/listen_profiles.py --profiles test1,라니 --ck models/aged_mix_s9000.pth --out /root/listen_me

배경: 시험대 블라인드 듣기(out/listen_mix)에서 한국어 섞은 나이 든 모델 9000단계가 3명 중 2명에서 뽑힘 (점수는 지금 앱이 높음).
      실제로 쓸 목소리(사용자·엄마)로도 귀로 확인한다.
지금 앱 = app.live._voice 그대로 (기본 모델 + 등록 녹음으로 맞춘 참조 조절 tune_enroll.pt) · 실시간 설정도 앱과 같음
새 모델 = 같은 참조 + 앱과 같은 참조 조절(pipeline.ref_tune.tune, 목표 = 품질 검사 통과한 등록 녹음 ECAPA 평균)
          → 앱의 기본 모델만 바꾸고 '목소리 맞추기'를 다시 하면 나올 소리
소리: 실제 동시통역 Gemini 영어 T1_000~002 (참조 조절 연습 문장 T1_005~009 와 안 겹침) + 진짜 목소리(평온 등록 녹음 하나)
목소리 녹음은 생체 정보: 결과 wav 는 /root(컨테이너 디스크)와 맥 out/ 에만. git 에 안 올림. 다 들으면 지울 것.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC = sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))[:3]


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--ck", required=True, help="비교할 기본 모델 가중치 (예: models/aged_mix_s9000.pth)")
    ap.add_argument("--tag", default="m9000")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from app.live import REF_MAX_S, _voice
    from pipeline import profile as prof
    from pipeline import ref_tune
    from pipeline import voice_learn as VL
    from pipeline.speaker_verify import emb_ecapa, emb_wavlm
    from pipeline.vc_stream import StreamVC, VCParams, load_dit
    from pipeline.vc_train import _centroids

    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=float(REF_MAX_S), extra_time=2.0,
                 out_gain=0.7, env_cap_db=0.0)
    srcs = [sf.read(s, dtype="float32") for s in SRC]
    ck_new = str((ROOT / a.ck).resolve()) if not Path(a.ck).is_absolute() else a.ck
    shared, new_dit, res, dits = None, None, {}, {}

    def _dev():
        return torch.device("cuda")
    for name in a.profiles.split(","):
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        clips = sorted((prof.profile_dir(name) / "clips").glob("*.wav"))
        clips = [c for c in clips if not VL.enroll_problem(*librosa.load(c, sr=None))]
        targets = _centroids(clips)
        real = next((c for c in clips if c.name.startswith("neutral_")), clips[0])
        y, sr = librosa.load(real, sr=22050)
        sf.write(d / "real.wav", librosa.effects.trim(y, top_db=35)[0][: 10 * sr], sr)
        ck, cfg, ref, kind, tune = _voice(name)
        print(f"[listen] {name}: 지금 앱 = {kind} · 등록 녹음 {len(clips)}개", flush=True)

        def save(tag, vc):
            parts = []
            for ys, s in srcs:
                torch.manual_seed(0)
                vc.reset()
                o = np.concatenate([vc.push(ys[i:i + s // 10], s) for i in range(0, len(ys), s // 10)] + [vc.flush()])
                parts += [librosa.effects.trim(o, top_db=40)[0], np.zeros(int(0.6 * vc.sr), np.float32)]
            w = np.concatenate(parts)
            sf.write(d / f"{tag}.wav", w, vc.sr)
            w16 = librosa.resample(w, orig_sr=vc.sr, target_sr=16000)
            sc = {"ecapa": round(float(unit(emb_ecapa(w16)) @ targets["ecapa"]) * 100, 1),
                  "wavlm": round(float(unit(emb_wavlm(w16)) @ targets["wavlm"]) * 100, 1)}
            res.setdefault(name, {})[tag] = sc
            print(f"[listen] {name} {tag} 저장 · ECAPA {sc['ecapa']} · WavLM {sc['wavlm']}", flush=True)

        if shared is None:
            vc = StreamVC(ck, cfg, ref, params=p)
            shared = (vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
            dits[ck] = vc.model
        else:
            if ck not in dits:
                dits[ck] = load_dit(ck, cfg, _dev())
            vc = StreamVC(ck, cfg, ref, params=p, models=(dits[ck], *shared))
        tuned = bool(tune) and ref_tune.load(vc, tune, ref)
        res.setdefault(name, {})["cur_kind"] = kind + (" (조절값 적용)" if tuned else "")
        save("cur", vc)
        if new_dit is None:
            new_dit = load_dit(ck_new, cfg, vc.device)
            for m in new_dit.values():
                m.requires_grad_(False)
        nvc = StreamVC(ck_new, cfg, ref, params=p, models=(new_dit, *shared))
        res[name]["tune_info"] = ref_tune.tune(nvc, targets["ecapa"])
        save(a.tag, nvc)
        del vc, nvc
        torch.cuda.empty_cache()
    (Path(a.out) / "scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[listen] 끝", flush=True)


if __name__ == "__main__":
    main()
