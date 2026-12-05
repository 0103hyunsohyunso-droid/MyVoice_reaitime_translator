"""변환 소리의 '버벅임'(this p-p-problem)과 '쏘트'(thought) 원인 가리기 (Pod, GPU, 약 2분).

  PYTHONPATH=/workspace/myvoice python scripts/vc_artifact_probe.py --spk zeroth_126 --sent T1_001 --out /root/probe

같은 영어 문장을 여러 방식으로 바꿔서 귀로 비교한다 (소리는 out 폴더에만, 확인 끝나면 지울 것)
  src            : Gemini 가 만든 원본 영어 (변환 전) → 여기서도 버벅이거나 '쏘트'면 Gemini 탓
  stream_r002    : 지금 앱 설정 (0.24초 조각, 뒤쪽 미리 보기 0.02초)
  stream_r010/020: 미리 보기만 0.1 / 0.2초로 늘림 → 버벅임이 사라지면 '조각 경계' 탓 (대신 지연이 그만큼 늘어남)
  offline_ko     : 조각 없이 문장 통째로 한 번에 변환, 한국어 참조 → 조각 탓인지 모델 탓인지
  offline_en     : 통째로, 영어 참조(Gemini 영어 다른 문장) → '쏘트'가 사라지면 '한국어 참조' 탓
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SR = 22050


def concat_ref(clips, out: Path, sec=25.0) -> str:
    import librosa
    import soundfile as sf
    ys, tot = [], 0.0
    for c in clips:
        y, _ = librosa.load(c, sr=SR)
        y, _ = librosa.effects.trim(y, top_db=35)
        ys += [y, np.zeros(int(0.15 * SR), np.float32)]
        tot += len(y) / SR
        if tot >= sec:
            break
    sf.write(out, np.concatenate(ys)[: int(sec * SR)], SR)
    return str(out)


def main():
    import librosa
    import soundfile as sf
    import torch
    import torchaudio
    from pipeline.vc_stream import StreamVC, VCParams
    ap = argparse.ArgumentParser()
    ap.add_argument("--spk", default="zeroth_126")
    ap.add_argument("--sent", default="T1_001")
    ap.add_argument("--out", default="/root/probe")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sd = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))
    ck = str(next((sd / "checkpoints" / "models--Plachta--Seed-VC" / "snapshots").glob("*/DiT_uvit_tat_xlsr_ema.pth")))
    cfg = str(sd / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml")
    gem = ROOT / "out" / "s2st" / "gemini_live"

    # 한국어 참조 = 실험과 같은 '앞 1분' 녹음 / 영어 참조 = 채점에 안 쓰는 Gemini 영어 문장들
    import soundfile as _sf
    clips, tot = [], 0.0
    for c in sorted((ROOT / "data" / "bank" / "zeroth" / a.spk).glob("*.wav")):
        if tot >= 60:
            break
        clips.append(c)
        tot += _sf.info(c).duration
    ref_ko = concat_ref(clips, out / "_ref_ko.wav")
    ref_en = concat_ref(sorted(gem.glob("T1_*.wav"))[5:10], out / "_ref_en.wav")

    y, sr = sf.read(gem / f"{a.sent}.wav", dtype="float32")
    sf.write(out / "src.wav", librosa.effects.trim(y, top_db=40)[0], sr)

    def stream(vc, right):
        vc.p.extra_time_right = right
        torch.manual_seed(0)
        vc.reset()
        o = np.concatenate([vc.push(y[i:i + sr // 10], sr) for i in range(0, len(y), sr // 10)] + [vc.flush()])
        return librosa.effects.trim(o, top_db=40)[0]

    def offline(vc):
        torch.manual_seed(0)
        y22 = torch.from_numpy(librosa.resample(y, orig_sr=sr, target_sr=SR)).to(vc.device)
        with torch.no_grad():
            w16 = torchaudio.functional.resample(y22, SR, 16000)
            s = vc.semantic_fn(w16.unsqueeze(0))
            cond = vc.model.length_regulator(s, ylens=torch.LongTensor([len(y22) // vc.hop]).to(vc.device),
                                             n_quantizers=3, f0=None)[0]
            cat = torch.cat([vc.prompt, cond], 1)
            with torch.autocast("cuda", dtype=torch.float16):
                mel = vc.model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(vc.device), vc.mel_ref, vc.style,
                                             None, n_timesteps=vc.p.diffusion_steps, inference_cfg_rate=vc.p.inference_cfg_rate)
                w = vc.vocoder(mel[:, :, vc.mel_ref.size(-1):]).squeeze().float().cpu().numpy()
        return librosa.effects.trim(np.clip(w * vc.p.out_gain, -1, 1), top_db=40)[0]

    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25, extra_time=2.0, out_gain=0.7)
    vc = StreamVC(ck, cfg, ref_ko, params=p)
    for r in (0.02, 0.10, 0.20):
        sf.write(out / f"stream_r{int(round(r * 100)):03d}.wav", stream(vc, r), vc.sr)
        print(f"[probe] stream 미리 보기 {r}초 저장", flush=True)
    sf.write(out / "offline_ko.wav", offline(vc), vc.sr)
    vc.set_reference(ref_en)
    sf.write(out / "offline_en.wav", offline(vc), vc.sr)
    for f in out.glob("_ref_*.wav"):
        f.unlink()
    print(f"[probe] 끝 → {out}", flush=True)


if __name__ == "__main__":
    main()
