"""실시간 내 목소리 변환 (Seed-VC 를 '조각 단위'로 스트리밍) — 실시간 번역기 B 경로의 '목소리' 부분.

Gemini 가 보내 주는 영어 소리를 block_time(기본 0.18초) 조각마다 내 목소리로 바꿔서 바로 내보낸다.
Seed-VC 저장소의 real-time-gui.py 와 같은 방식이다 (마이크·스피커 부분만 빼고 그대로 옮김):
  - 조각 하나를 바꿀 때 앞쪽 2.5초(발음 인식용)·0.5초(변환용)를 문맥으로 같이 넣어 자연스럽게 만들고
  - 뒤쪽은 0.02초만 미리 본다 (오래 기다리지 않게)
  - 조각끼리 이어 붙일 때는 0.04초를 겹쳐서 가장 잘 맞는 위치를 찾아(SOLA) 부드럽게 섞는다
변환이 추가하는 지연 ≈ 조각 길이(0.18) + 겹침(0.04) + 미리 보기(0.02) + 계산 시간.

    vc = StreamVC(checkpoint, config_yml, reference_wav)       # GPU 에 모델 올리기 (한 번)
    out = vc.push(pcm_float32, sr_in=24000)                     # 들어온 만큼 바꿔서 돌려줌 (vc.sr = 22050 Hz)
    out = vc.flush()                                            # 말이 끝났을 때 남은 꼬리까지 내보내기

라이선스: Seed-VC 는 GPL-3.0 (연구·시연용). 코드 위치 SEEDVC_DIR (기본 /workspace/seed-vc).
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEEDVC_DIR = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))


@dataclass
class VCParams:
    block_time: float = 0.18          # 한 번에 바꾸는 조각 길이 (초). 짧을수록 빠르지만 계산이 잦아짐
    crossfade_time: float = 0.04      # 조각 이음새 겹침
    extra_time_ce: float = 2.5        # 발음 인식(XLSR)에 넣는 앞쪽 문맥
    extra_time: float = 0.5           # 변환(DiT)에 넣는 앞쪽 문맥
    extra_time_right: float = 0.02    # 뒤쪽 미리 보기
    diffusion_steps: int = 10         # 변환 반복 횟수 (오프라인 실험은 25)
    inference_cfg_rate: float = 0.7
    max_prompt_length: float = 3.0    # 내 목소리 참조 음성 길이 (초)
    fp16: bool = True
    silence_rms: float = 1e-3         # 이보다 조용하면 변환하지 않고 무음 (GPU 아끼기 + 잡음 방지)
    # 말 시작 문턱 (12-11): 무음 뒤에는 이보다 커야 변환을 시작한다 (말 도중·말 끝은 silence_rms 그대로 → 끝소리 안 잘림).
    # 원본 말 앞의 아주 작은 숨(−57 dB)을 모델이 '스읍' 숨소리(−40 dB, 0.35초)로 키워 냄 (사용자가 들음).
    # 2e-3 이면 0.13초 · −54 dB, 낱말은 그대로 (12-11 동시통역 6문장). None 이면 silence_rms 만.
    start_rms: float | None = None
    out_gain: float = 1.0             # 출력 소리 크기 배율. 1이 아니면 보코더의 0.99 자르기(클리핑)를 풀고 이 배율로 줄임
    # 말 시작 터짐 막기 (12-06): 말이 끊겼다 다시 시작할 때 첫 낱말(0.2~0.5초)이 원본보다 8~20 dB 크게 나와 '팍' 터진다.
    # 특히 조용히 시작하는 's'·'sh' 같은 소리를 모음만큼 크게 냄 (엄마 목소리 시험 5문장 모두. 발음 인식기 크기 맞춤·
    # 미리 보기 길이 0.4초까지 바꿔도 그대로 → 모델 버릇). 출력 20 ms 칸 크기가 '원본 크기 × 평소 출력/원본 비' 보다
    # 무음 뒤 env_onset_s 초 동안은 env_cap_db, 그 밖에서는 env_body_cap_db 넘게 크면 줄인다.
    # 원본 크기는 앞뒤 40·20 ms 중 가장 큰 값 (시점이 조금 어긋나도 말 시작을 지우지 않게). None 이면 끔.
    env_cap_db: float | None = None
    env_body_cap_db: float | None = None
    env_onset_s: float = 0.8
    env_prior_db: float = -2.0        # 평소 출력/원본 크기 비를 아직 모를 때(연결 첫 말) 쓰는 값 (out_gain 전, 엄마 목소리 시험 6문장 −4~0 dB)


def _stub_dac() -> None:
    """Seed-VC 의 length_regulator.py 는 `from dac.nn.quantize import VectorQuantize` 를 하지만,
    xlsr-tiny 설정(vector_quantize: false)에서는 쓰지 않는다. dac 패키지는 tensorboard 등 큰 의존성을
    끌어오므로 설치하지 않고 빈 껍데기 모듈로 대신한다 (진짜 dac 가 제대로 깔려 있으면 그걸 씀)."""
    try:
        from dac.nn.quantize import VectorQuantize  # noqa: F401
        return
    except Exception:
        pass
    import types
    for n in [k for k in sys.modules if k == "dac" or k.startswith("dac.")]:
        del sys.modules[n]                               # 반쯤 import 된 것 지우기
    for n in ("dac", "dac.nn", "dac.nn.quantize"):
        sys.modules[n] = types.ModuleType(n)
    sys.modules["dac.nn.quantize"].VectorQuantize = None


def _seedvc_import_path() -> None:
    os.environ.setdefault("HF_HUB_CACHE", str(SEEDVC_DIR / "checkpoints" / "hf_cache"))
    if str(SEEDVC_DIR) not in sys.path:
        sys.path.insert(0, str(SEEDVC_DIR))
    _stub_dac()


def load_dit(checkpoint: str, config_path: str, device):
    """사람마다 다른 부분(변환 본체 DiT, 약 114 MB)만 불러오기. 발음 인식기·보코더·화자 특징기는 같이 쓴다."""
    _seedvc_import_path()
    import yaml
    from modules.commons import build_model, load_checkpoint, recursive_munch
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    mp = recursive_munch(cfg["model_params"])
    mp.dit_type = "DiT"
    model = build_model(mp, stage="DiT")
    model, _, _, _ = load_checkpoint(model, None, checkpoint, load_only_params=True,
                                     ignore_modules=[], is_distributed=False)
    for k in model:
        model[k].eval()
        model[k].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    return model


def load_seedvc(checkpoint: str, config_path: str, device, fp16: bool = True):
    """Seed-VC 모델 묶음 불러오기 (real-time-gui.py 의 load_models 와 같음, 경로만 절대 경로로)."""
    _seedvc_import_path()
    import torch
    import yaml
    from huggingface_hub import hf_hub_download
    from modules.commons import recursive_munch

    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    mp = recursive_munch(cfg["model_params"])
    model = load_dit(checkpoint, config_path, device)

    ck = str(SEEDVC_DIR / "checkpoints")
    from modules.campplus.DTDNN import CAMPPlus
    campplus = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus.load_state_dict(torch.load(hf_hub_download("funasr/campplus", "campplus_cn_common.bin", cache_dir=ck),
                                        map_location="cpu"))
    campplus.eval().to(device)

    # 보코더(소리 만들기)·발음 인식기: 실시간용 작은 모델(xlsr-tiny)은 HiFT + XLSR,
    # 큰 모델(whisper-small, 12-07 시험)은 BigVGAN + Whisper 인코더 — Seed-VC real-time-gui.py 와 같게 불러옴
    if mp.vocoder.type == "hifigan":
        from modules.hifigan.f0_predictor import ConvRNNF0Predictor
        from modules.hifigan.generator import HiFTGenerator
        hc = yaml.safe_load(open(SEEDVC_DIR / "configs" / "hifigan.yml", encoding="utf-8"))
        vocoder = HiFTGenerator(**hc["hift"], f0_predictor=ConvRNNF0Predictor(**hc["f0_predictor"]))
        vocoder.load_state_dict(torch.load(hf_hub_download("FunAudioLLM/CosyVoice-300M", "hift.pt", cache_dir=ck),
                                           map_location="cpu"))
        vocoder.eval().to(device)
    elif mp.vocoder.type == "bigvgan":
        from modules.bigvgan import bigvgan
        vocoder = bigvgan.BigVGAN.from_pretrained(mp.vocoder.name, use_cuda_kernel=False)
        vocoder.remove_weight_norm()
        vocoder = vocoder.eval().to(device)
    else:
        raise ValueError(f"모르는 보코더: {mp.vocoder.type}")

    name = mp.speech_tokenizer.name
    if mp.speech_tokenizer.type == "xlsr":
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
        w2v = Wav2Vec2Model.from_pretrained(name)
        w2v.encoder.layers = w2v.encoder.layers[: mp.speech_tokenizer.output_layer]
        w2v = w2v.to(device).eval().half()

        def semantic_fn(w16):                     # (1, T) 16 kHz → (1, T/320, 1024)
            x = fe([w16[0].cpu().numpy()], return_tensors="pt", return_attention_mask=True,
                   padding=True, sampling_rate=16000).to(device)
            with torch.no_grad():
                return w2v(x.input_values.half()).last_hidden_state.float()
    elif mp.speech_tokenizer.type == "whisper":
        from transformers import AutoFeatureExtractor, WhisperModel
        wm = WhisperModel.from_pretrained(name, torch_dtype=torch.float16).to(device)
        del wm.decoder
        fe = AutoFeatureExtractor.from_pretrained(name)

        def semantic_fn(w16):                     # (1, T) 16 kHz → (1, T/320 + 1, 768)
            x = fe([w16[0].cpu().numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
            feats = wm._mask_input_features(x.input_features, attention_mask=x.attention_mask).to(device)
            with torch.no_grad():
                o = wm.encoder(feats.to(wm.encoder.dtype), head_mask=None, output_attentions=False,
                               output_hidden_states=False, return_dict=True)
            return o.last_hidden_state.float()[:, : w16.size(-1) // 320 + 1]
    else:
        raise ValueError(f"모르는 발음 인식기: {mp.speech_tokenizer.type}")

    sp = cfg["preprocess_params"]["spect_params"]
    mel_args = {
        "n_fft": sp["n_fft"], "win_size": sp["win_length"], "hop_size": sp["hop_length"],
        "num_mels": sp["n_mels"], "sampling_rate": cfg["preprocess_params"]["sr"],
        "fmin": sp.get("fmin", 0), "fmax": None if sp.get("fmax", "None") == "None" else 8000, "center": False,
    }
    from modules.audio import mel_spectrogram

    def to_mel(x):
        return mel_spectrogram(x, **mel_args)

    return model, semantic_fn, vocoder, campplus, to_mel, mel_args


class StreamVC:
    """조각 단위 실시간 음성 변환기. 한 번에 한 사람(한 연결)만 쓴다 — 사람마다 reset() 또는 새 상태."""

    def __init__(self, checkpoint: str, config_path: str, reference_wav: str,
                 params: VCParams | None = None, device=None, models=None):
        import torch
        self.torch = torch
        self.p = params or VCParams()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        (self.model, self.semantic_fn, self.vocoder, self.campplus,
         self.to_mel, self.mel_args) = models or load_seedvc(checkpoint, config_path, self.device, self.p.fp16)
        self.sr = self.mel_args["sampling_rate"]          # 출력 샘플레이트 (22050)
        self.hop = self.mel_args["hop_size"]
        # HiFT 보코더는 출력을 ±0.99 에서 잘라(clamp) 큰 소리가 찌그러진다 (실시간 출력의 10문장 모두에서 확인).
        # out_gain 을 쓰면 자르기를 풀고(±10) 전체를 그만큼 줄인 뒤 마지막에만 ±1 로 자른다.
        self.vocoder.audio_limit = 10.0 if self.p.out_gain != 1.0 else 0.99
        self.set_reference(reference_wav)
        self.reset()

    # ---------- 내 목소리 참조 ----------
    def set_reference(self, path: str) -> None:
        import librosa
        import torchaudio
        torch = self.torch
        ref, _ = librosa.load(path, sr=self.sr)
        ref = torch.from_numpy(ref[: int(self.sr * self.p.max_prompt_length)]).to(self.device)
        with torch.no_grad():
            w16 = torchaudio.functional.resample(ref, self.sr, 16000)
            s_ori = self.semantic_fn(w16.unsqueeze(0))
            feat = torchaudio.compliance.kaldi.fbank(w16.unsqueeze(0), num_mel_bins=80, dither=0,
                                                     sample_frequency=16000)
            feat = feat - feat.mean(dim=0, keepdim=True)
            self.style = self.campplus(feat.unsqueeze(0))
            self.mel_ref = self.to_mel(ref.unsqueeze(0))
            lens = torch.LongTensor([self.mel_ref.size(2)]).to(self.device)
            self.prompt = self.model.length_regulator(s_ori, ylens=lens, n_quantizers=3, f0=None)[0]

    # ---------- 버퍼 ----------
    def reset(self) -> None:
        """새 대화(새 연결) 시작: 버퍼 비우기. 모델·참조는 그대로."""
        torch, p, sr = self.torch, self.p, self.sr
        self.zc = zc = sr // 50                                   # 20 ms (= 441 샘플 @22050)
        fr = lambda t: int(round(t * sr / zc)) * zc               # 20 ms 단위로 맞춤
        self.block = fr(p.block_time)
        self.cross = fr(p.crossfade_time)
        self.sola_buf = min(self.cross, 4 * zc)
        self.sola_search = zc
        self.extra = fr(p.extra_time_ce)
        self.extra_right = fr(p.extra_time_right)
        total = self.extra + self.cross + self.sola_search + self.block + self.extra_right
        self.in16 = torch.zeros(320 * total // zc, device=self.device)   # 최근 입력 (16 kHz)
        self.block16 = 320 * self.block // zc
        self.skip_head = self.extra // zc
        self.skip_tail = self.extra_right // zc
        self.ret_len = (self.block + self.sola_buf + self.sola_search) // zc
        self.ce_dit = int((p.extra_time_ce - p.extra_time) * 50)
        w = torch.linspace(0.0, 1.0, steps=self.sola_buf, device=self.device)
        self.fade_in = torch.sin(0.5 * np.pi * w) ** 2
        self.fade_out = 1 - self.fade_in
        self.sola = torch.zeros(self.sola_buf, device=self.device)
        self.pending = np.zeros(0, np.float32)     # 아직 조각이 안 된 입력 (입력 샘플레이트)
        self.hist = None                           # 직전 입력 꼬리 (리샘플 이음새용)
        self.sr_in = None
        self.proc_ms: list[float] = []             # 조각마다 걸린 계산 시간
        self.n_silent = 0
        self.idle = True                           # 직전 조각이 무음이었나 (말 시작 문턱용)
        self.env_body: list[float] = []            # 말 시작 터짐 막기: 말 시작이 아닌 칸의 출력/원본 크기 비 (최근 10초)
        self.env_g = 1.0                           # 직전 칸의 줄임 배율
        self.env_age = 0                           # 무음(또는 연결 시작) 뒤 지난 칸 수 (20 ms 단위)
        self.n_capped = 0                          # 줄인 칸 수 (확인용)

    # ---------- 변환 ----------
    def _infer(self):
        torch, p = self.torch, self.p
        s_alt = self.semantic_fn(self.in16.unsqueeze(0))[:, self.ce_dit:]
        tlen = int((self.skip_head + self.ret_len + self.skip_tail - self.ce_dit) / 50 * self.sr // self.hop)
        cond = self.model.length_regulator(s_alt, ylens=torch.LongTensor([tlen]).to(self.device),
                                           n_quantizers=3, f0=None)[0]
        cat = torch.cat([self.prompt, cond], dim=1)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16 if p.fp16 else torch.float32):
            mel = self.model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(self.device), self.mel_ref,
                                           self.style, None, n_timesteps=p.diffusion_steps,
                                           inference_cfg_rate=p.inference_cfg_rate)
            mel = mel[:, :, self.mel_ref.size(-1):]
            wave = self.vocoder(mel).squeeze().float()
        out_len = self.ret_len * self.sr // 50
        tail = self.skip_tail * self.sr // 50
        return wave[-out_len - tail: (-tail if tail else None)]

    def _step(self, x_in: np.ndarray) -> np.ndarray:
        """입력 한 조각(입력 샘플레이트, 조각 길이만큼) → 출력 한 조각(self.block 샘플)."""
        import torch.nn.functional as F
        from scipy.signal import resample_poly
        torch = self.torch
        t0 = time.perf_counter()
        zc_in = self.sr_in // 50
        if self.hist is None:
            self.hist = np.zeros(2 * zc_in, np.float32)
        x16 = resample_poly(np.concatenate([self.hist, x_in]), 16000, self.sr_in).astype(np.float32)[320:]
        self.hist = x_in[-2 * zc_in:].copy()
        self.in16[:-self.block16] = self.in16[self.block16:].clone()
        self.in16[-len(x16):] = torch.from_numpy(x16).to(self.device)

        # 이번 출력이 다루는 입력 구간(+미리 보기)이 조용하면 변환 생략
        span = 320 * (self.ret_len + self.skip_tail)
        thr = self.p.silence_rms
        if self.idle and self.p.start_rms is not None:
            thr = max(thr, self.p.start_rms)
        if float(self.in16[-span:].square().mean().sqrt()) < thr:
            self.idle = True
            # 12-09 말 끝 '퍽': 직전 조각이 소리가 남은 채 끝나고 바로 0 이 오면 뚝 끊겨 튄다 (더빙 186줄 중 12줄).
            # 직전 조각이 이어서 낼 소리(SOLA 꼬리)를 서서히 줄여 내보내고 나서 무음.
            out = np.zeros(self.block, np.float32)
            tail = (self.sola * self.fade_out).cpu().numpy().astype(np.float32) * self.env_g
            if self.p.out_gain != 1.0:
                tail = np.clip(tail * self.p.out_gain, -1.0, 1.0)
            out[: len(tail)] = tail[: self.block]
            self.sola.zero_()
            self.env_g = 1.0
            self.env_age = 0
            self.n_silent += 1
            self.proc_ms.append((time.perf_counter() - t0) * 1000)
            return out

        self.idle = False
        with torch.no_grad():
            wav = self._infer()
            # SOLA: 직전 조각 꼬리와 가장 잘 맞는 위치를 찾아 겹쳐 잇기
            conv_in = wav[None, None, : self.sola_buf + self.sola_search]
            nom = F.conv1d(conv_in, self.sola[None, None, :])
            den = torch.sqrt(F.conv1d(conv_in ** 2, torch.ones(1, 1, self.sola_buf, device=self.device)) + 1e-8)
            off = int(torch.argmax(nom[0, 0] / den[0, 0]).item())
            wav = wav[off:].clone()
            wav[: self.sola_buf] = wav[: self.sola_buf] * self.fade_in + self.sola * self.fade_out
            self.sola[:] = wav[self.block: self.block + self.sola_buf]
            out = wav[: self.block].cpu().numpy().astype(np.float32)
        if self.p.env_cap_db is not None:
            out = self._env_cap(out, self.in16[-(span + 640):].cpu().numpy())
        if self.p.out_gain != 1.0:
            out = np.clip(out * self.p.out_gain, -1.0, 1.0)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.proc_ms.append((time.perf_counter() - t0) * 1000)
        return out

    def _env_cap(self, out: np.ndarray, ext: np.ndarray) -> np.ndarray:
        """출력 20 ms 칸이 '원본 크기 × 평소 비' 보다 (무음 뒤 env_onset_s 초 동안) env_cap_db · (그 밖) env_body_cap_db
        넘게 크면 줄인다. ext = 이번 출력에 해당하는 16 kHz 원본 + 앞 2칸 + 뒤 미리 보기.
        줄일 때는 바로(많아야 24 dB), 풀 때는 칸마다 3 dB."""
        fo, fi = self.zc, 320
        m = len(ext) // fi
        ir = np.sqrt((ext[: m * fi].reshape(m, fi) ** 2).mean(1)) + 1e-9
        n = min(len(out) // fo, m - 2)
        if n <= 0:
            return out
        irs = np.array([ir[j: j + 4].max() for j in range(n)])       # 원본 칸 j+2 의 앞 2칸·뒤 1칸 중 최대
        orms = np.sqrt((out[: n * fo].reshape(n, fo) ** 2).mean(1)) + 1e-9
        age = self.env_age + np.arange(n)
        self.env_age += n
        onset = age < int(self.p.env_onset_s * 50)
        body = ~onset & (irs > 3e-3) & (orms > 3e-3)
        self.env_body = (self.env_body + list(orms[body] / irs[body]))[-500:]
        k = float(np.median(self.env_body)) if len(self.env_body) >= 25 else 10 ** (self.p.env_prior_db / 20)
        bc = self.p.env_body_cap_db
        lim = np.where(onset, self.p.env_cap_db, 99.0 if bc is None else bc)
        g = np.clip(irs * k * 10 ** (lim / 20) / orms, 10 ** (-24 / 20), 1.0)
        gs = np.empty(n)
        prev = g0 = self.env_g
        for j in range(n):
            prev = min(g[j], prev * 1.41)
            gs[j] = prev
        self.env_g = prev
        self.n_capped += int((gs < 0.99).sum())
        centers = np.concatenate([[0.0], (np.arange(n) + 0.5) * fo])   # 조각 첫 샘플은 직전 조각 끝 배율에서 이어서
        gain = np.interp(np.arange(len(out)), centers, np.concatenate([[g0], gs]))
        return (out * gain).astype(np.float32)

    def push(self, x: np.ndarray, sr_in: int) -> np.ndarray:
        """입력 소리를 넣으면, 조각이 찰 때마다 변환해서 지금까지 나온 출력(self.sr)을 돌려준다."""
        if self.sr_in is None:
            assert sr_in % 50 == 0, "입력 샘플레이트는 50의 배수여야 함 (16000, 24000 등)"
            self.sr_in = sr_in
        assert sr_in == self.sr_in, "한 연결 안에서는 같은 샘플레이트로"
        self.pending = np.concatenate([self.pending, np.asarray(x, np.float32)])
        n_in = (self.block // self.zc) * (self.sr_in // 50)
        outs = []
        while len(self.pending) >= n_in:
            outs.append(self._step(self.pending[:n_in]))
            self.pending = self.pending[n_in:]
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        """말이 끝났을 때: 무음을 채워 넣어 아직 안 나온 꼬리(미리 보기·겹침 구간)까지 내보낸다."""
        if self.sr_in is None:
            return np.zeros(0, np.float32)
        n_in = (self.block // self.zc) * (self.sr_in // 50)
        need = (n_in - len(self.pending) % n_in) % n_in + n_in      # 남은 조각 채우기 + 꼬리용 한 조각
        return self.push(np.zeros(need, np.float32), self.sr_in)

    @property
    def algo_delay_s(self) -> float:
        """계산 시간을 뺀 구조적 지연 (조각 + 겹침 + 탐색 + 미리 보기)."""
        return (self.block + self.sola_buf + self.sola_search + self.extra_right) / self.sr
