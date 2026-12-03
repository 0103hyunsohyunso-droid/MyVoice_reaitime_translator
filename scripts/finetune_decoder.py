"""XTTS-v2 HiFi-GAN 디코더 화자 맞춤 파인튜닝 (2단계: GPT 파인튜닝 다음).

XTTS 합성 = GPT(텍스트 → 음성 토큰·잠재벡터) → HiFi-GAN 디코더(잠재벡터 + 화자 임베딩 → 파형).
finetune_xtts.py 는 GPT만 학습했고, 실제 소리를 만드는 디코더는 기본 모델 그대로였다.
여기서는 내 녹음을 정답으로 디코더(waveform_decoder)를 학습한다.

  1) 각 학습 문장: 내 녹음 → DVAE 음성 토큰 → (파인튜닝된) GPT를 정답 토큰으로 강제 진행(teacher forcing)
     → 잠재벡터 (실제 사용 때 디코더가 받는 입력과 같은 종류)
  2) 디코더(잠재벡터, 화자 임베딩) → 24 kHz 파형  vs  내 녹음
     손실 = 다중 해상도 log-mel L1 (0~10 kHz; 녹음이 22.05 kHz라 그 위 대역은 건드리지 않음)
     음량 차이는 손실에서 제외 (출력 음량은 기존 보정 로직이 처리)
  3) 검증 손실이 가장 낮은 에폭의 디코더 + GPT 가중치를 한 파일로 저장 → MYVOICE_XTTS_FT 로 그대로 사용

GAN 판별자 없이 mel 손실만 쓰므로 작은 학습률·적은 에폭으로 '살짝' 맞춘다 (과하면 소리가 뭉개짐).

실험 결과 (2026-11-05, RTX 4090, ft_all 위에서):
  lr 2e-5 → 1에폭부터 발산 (검증 mel 0.687 → 1.09 → 1.58)
  lr 2e-6 → 2에폭에서 검증 mel 0.634 (-7.6%)로 최저, 이후 다시 상승
  하지만 목소리 유사도(ECAPA)는 ft_all 93.2% → 87.0% 로 하락 (WavLM 98.4% → 87.4%)
  → mel 손실만으로는 화자 특성이 뭉개짐. 현재 권장 모델은 디코더 학습 없는 ft_all.

실행: bash runpod/bg.sh ft_all_dec python scripts/finetune_decoder.py --gpt models/ft_all.pth --tag all_dec --epochs 3
결과 확인: 검증 mel 손실이 epoch 0(기본 디코더)보다 내려가는지 + 합성음이 뭉개지지 않는지 직접 들어보기
"""
import argparse
import os
import random
import time

os.environ.setdefault("COQUI_TOS_AGREED", "1")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from pipeline import config, tts  # noqa: E402
from pipeline.corpus import corpus_dir, pick_refs, read_meta  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="hyunseo")
    ap.add_argument("--gpt", required=True, help="finetune_xtts.py 출력 (.pth)")
    ap.add_argument("--tag", default="dec")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-6, help="2e-5 는 발산함 (위 실험 결과)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_s", type=float, default=9.0)
    ap.add_argument("--save_dir", default=str(config.MODEL_DIR))
    a = ap.parse_args()

    import torch
    import torchaudio
    from TTS.tts.layers.tortoise.arch_utils import TorchMelSpectrogram
    from TTS.tts.layers.xtts.dvae import DiscreteVAE

    corpus = corpus_dir(a.name)
    m = tts.load()
    tts.apply_finetune(m, a.gpt)
    dev = next(m.parameters()).device
    m.gpt.eval()

    # 조건 벡터: 앱에서 쓸 것과 같은 방식 (학습 문장 일부를 참조로)
    refs = pick_refs(corpus)
    g_np, s_np = tts.conditioning_from_files(refs)
    torch.set_grad_enabled(True)  # tts.load() 가 추론용으로 꺼 둔 것을 다시 켬
    gcl = torch.as_tensor(g_np).to(dev)
    spk = torch.as_tensor(s_np).to(dev)

    files = tts.model_files()
    dvae = DiscreteVAE(channels=80, normalization=None, positional_dims=1, num_tokens=1024, codebook_dim=512,
                       hidden_dim=512, num_resnet_blocks=3, kernel_size=3, num_layers=2, use_transposed_convs=False)
    dvae.load_state_dict(torch.load(files["dvae"], map_location="cpu", weights_only=False), strict=False)
    dvae = dvae.to(dev).eval()
    mel_dvae = TorchMelSpectrogram(mel_norm_file=files["mel"], sampling_rate=22050).to(dev)

    def prepare(rows, lang):
        items = []
        for r in rows:
            path = corpus / r["audio_file"]
            if sf.info(path).duration > a.max_s:
                continue
            y22, _ = librosa.load(path, sr=22050)
            y24, _ = librosa.load(path, sr=24000)
            with torch.no_grad():
                w = torch.tensor(y22, dtype=torch.float32, device=dev)[None, None]
                codes = dvae.get_codebook_indices(mel_dvae(w))
                tt = torch.IntTensor(m.tokenizer.encode(r["text"].strip().lower(), lang=lang)).unsqueeze(0).to(dev)
                lat = m.gpt(tt, torch.tensor([tt.shape[-1]], device=dev), codes,
                            torch.tensor([codes.shape[-1] * m.gpt.code_stride_len], device=dev),
                            cond_latents=gcl, return_attentions=False, return_latent=True)
            items.append({"lat": lat.detach(), "gt": torch.tensor(y24, dtype=torch.float32)})
        return items

    train, val = [], []
    for lg in ("ko", "en"):
        train += prepare(read_meta(corpus / f"train_{lg}.csv"), lg)
        val += prepare(read_meta(corpus / f"val_{lg}.csv"), lg)
    print(f"[data] 학습 {len(train)}문장 · 검증 {len(val)}문장 (참조 {len(refs)}개)", flush=True)

    mels = [torchaudio.transforms.MelSpectrogram(24000, n_fft=n, win_length=n, hop_length=n // 4, n_mels=80,
                                                 f_min=0, f_max=10000, power=1.0).to(dev)
            for n in (512, 1024, 2048)]

    def mel_loss(out, gt):
        n = min(out.shape[-1], gt.shape[-1])
        out, gt = out[..., :n], gt[..., :n]
        gt = gt * (out.detach().pow(2).mean().sqrt() / (gt.pow(2).mean().sqrt() + 1e-8))  # 음량 차이 제거
        return sum(torch.nn.functional.l1_loss(torch.log(M(out).clamp(min=1e-5)), torch.log(M(gt).clamp(min=1e-5)))
                   for M in mels) / len(mels)

    dec = m.hifigan_decoder
    wd = dec.waveform_decoder
    for p in m.parameters():
        p.requires_grad_(False)
    for p in wd.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(wd.parameters(), lr=a.lr, betas=(0.8, 0.99), weight_decay=0.0)

    def evaluate():
        wd.eval()
        with torch.no_grad():
            v = [mel_loss(dec(it["lat"], g=spk).squeeze(), it["gt"].to(dev)).item() for it in val]
        wd.train()
        return float(np.mean(v)) if v else float("nan")

    best = evaluate()
    best_state = {k: v.detach().clone().cpu() for k, v in wd.state_dict().items()}
    print(f"[epoch 0] 검증 mel 손실 {best:.4f} (기본 디코더)", flush=True)
    wd.train()
    rng = random.Random(0)
    for ep in range(1, a.epochs + 1):
        t0, tl = time.time(), []
        rng.shuffle(train)
        opt.zero_grad()
        for i, it in enumerate(train, 1):
            out = dec(it["lat"], g=spk).squeeze()
            loss = mel_loss(out, it["gt"].to(dev))
            (loss / a.accum).backward()
            tl.append(loss.item())
            if i % a.accum == 0 or i == len(train):
                torch.nn.utils.clip_grad_norm_(wd.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        v = evaluate()
        print(f"[epoch {ep}] 학습 {np.mean(tl):.4f} · 검증 {v:.4f} · {time.time() - t0:.0f}초", flush=True)
        if v < best:
            best = v
            best_state = {k: v_.detach().clone().cpu() for k, v_ in wd.state_dict().items()}

    gpt_sd = torch.load(a.gpt, map_location="cpu", weights_only=False)["gpt"]
    os.makedirs(a.save_dir, exist_ok=True)
    dst = os.path.join(a.save_dir, f"ft_{a.tag}.pth")
    torch.save({"gpt": gpt_sd, "decoder": {k: v.half() for k, v in best_state.items()},
                "base_gpt": os.path.basename(a.gpt), "val_mel": best}, dst)
    print(f"[save] {dst}  ({os.path.getsize(dst) / 1e9:.2f} GB, 최저 검증 손실 {best:.4f})", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
