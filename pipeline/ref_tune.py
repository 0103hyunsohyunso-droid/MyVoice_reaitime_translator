"""참조 조절: 변환 모델은 그대로 두고, 참조 스펙트로그램(mel_ref)과 목소리 지문(style)만 고쳐서 새 사용자 목소리에 맞춘다.

왜 (2026-12-05 실험 scripts/ref_tune_exp.py, logs/ref_tune/summary.json):
  새 사용자 10명(Zeroth 공개 데이터), 사람마다 1분 녹음으로 맞추고, 안 본 녹음 6분으로 채점 (ECAPA, 실시간 변환)
    학습 없음 38.7 · 학습 500단계 45.8 · 참조 조절 65.3  (10명 모두 개선)
  최적화에 쓰지 않은 다른 화자 모델(WavLM)로도 83.2 → 91.2. 발음(받아쓰기 오류율)은 2.9% → 3.7% 로 거의 그대로.
  사람 귀 블라인드 시험에서도 참조 조절이 가장 닮았다. 4090 에서 약 45초, 저장 약 1.5 MB (학습 모델은 115 MB).
방법: [참조 → DiT(오일러 6단계, CFG 그대로) → HiFT 보코더 → ECAPA] 를 미분해서 '그 사람 녹음 ECAPA 평균'과의
  코사인을 올린다. 처음 값에서 멀어지는 만큼 벌점(L2)을 준다.
  연습 문장: Gemini 영어 T1_005~009 의 3초 구간. vc_train 의 채점용 T1_000~004 와 겹치지 않게 한다.

    from pipeline import ref_tune
    info = ref_tune.tune(vc, target_emb)        # vc.mel_ref · vc.style 을 고친 값으로 바꿈 (GPU 필요)
    ref_tune.save(vc, path, ref_path, info)
    ref_tune.load(vc, path, ref_path)           # 다음 연결부터: 같은 참조 음성일 때만 적용
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import config

PRACTICE_SRC = config.ROOT / "out" / "s2st" / "gemini_live"
PRACTICE_IDS = [f"T1_{i:03d}" for i in range(5, 10)]


def _file_hash(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


def practice_sources(sr: int) -> list[np.ndarray]:
    import librosa
    ys = []
    for sid in PRACTICE_IDS:
        p = PRACTICE_SRC / f"{sid}.wav"
        if p.exists():
            y, s0 = librosa.load(p, sr=None)
            ys.append(librosa.resample(librosa.effects.trim(y, top_db=35)[0], orig_sr=s0, target_sr=sr))
    if not ys:
        raise FileNotFoundError(f"참조 조절 연습 문장이 없어요: {PRACTICE_SRC}/T1_005~009.wav")
    return ys


def _ecapa():
    from . import speaker_verify as SV
    SV.emb_ecapa((np.random.default_rng(0).standard_normal(16000) * 1e-2).astype(np.float32))   # 모델 올리기
    m = SV._m["ecapa"]
    for mod in m.mods.values():
        mod.requires_grad_(False)
    return m


class _Diff:
    """StreamVC 의 모델로 '미분 가능한' 오프라인 변환과 ECAPA 를 만든다."""

    def __init__(self, vc):
        import torch
        self.vc, self.torch, self.dev = vc, torch, vc.device
        for m in [vc.vocoder, vc.campplus, *vc.model.values()]:
            m.requires_grad_(False)
        self.ecapa = _ecapa()

    def cond(self, y22):
        import torchaudio
        torch, vc = self.torch, self.vc
        with torch.no_grad():
            w16 = torchaudio.functional.resample(y22, vc.sr, 16000)
            s = vc.semantic_fn(w16.unsqueeze(0))
            n = int(len(y22) // vc.hop)
            return vc.model.length_regulator(s, ylens=torch.LongTensor([n]).to(self.dev), n_quantizers=3, f0=None)[0]

    def wave(self, prompt, cond, mel_ref, style, steps, noise, grad=True):
        """DiT 오일러 풀이(seed-vc solve_euler 와 같은 식) → HiFT. inference_mode 를 쓰지 않아서 미분 가능."""
        import torch.utils.checkpoint as cp
        torch, vc = self.torch, self.vc
        est, r = vc.model.cfm.estimator, vc.p.inference_cfg_rate
        mu = torch.cat([prompt, cond], 1)
        P, T = mel_ref.size(-1), mu.size(1)
        lens = torch.LongTensor([T]).to(self.dev)
        prompt_x = torch.cat([mel_ref, torch.zeros(1, 80, T - P, device=self.dev)], -1)
        zp = torch.zeros(1, 80, P, device=self.dev)
        x = torch.cat([zp, noise[..., P:]], -1)
        ts = torch.linspace(0, 1, steps + 1, device=self.dev)

        def f(x, px, st, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d = est(torch.cat([x, x]), torch.cat([px, torch.zeros_like(px)]), lens, t.repeat(2),
                        torch.cat([st, torch.zeros_like(st)]), torch.cat([mu, torch.zeros_like(mu)]))
            a, b = d.float().chunk(2)
            return (1.0 + r) * a - r * b

        for i in range(steps):
            t, dt = ts[i], ts[i + 1] - ts[i]
            d = cp.checkpoint(f, x, prompt_x, style, t, use_reentrant=False) if grad else f(x, prompt_x, style, t)
            x = torch.cat([zp, (x + dt * d)[..., P:]], -1)
        return vc.vocoder(x[..., P:].float()).reshape(-1)      # HiFT (1, T) · BigVGAN (1, 1, T) → (T,)

    def emb(self, w22):
        import torchaudio
        torch = self.torch
        w16 = torchaudio.functional.resample(w22, self.vc.sr, 16000).unsqueeze(0)
        lens = torch.ones(1, device=self.dev)
        f = self.ecapa.mods.compute_features(w16)
        f = self.ecapa.mods.mean_var_norm(f, lens)
        e = self.ecapa.mods.embedding_model(f, lens).reshape(-1)
        return e / e.norm()


def tune(vc, target: np.ndarray, iters: int = 120, lr: float = 0.05, lam: float = 0.5, bs: int = 2, seg: int = 260,
         steps: int = 6, tune_style: bool = True, seed: int = 0, log=print, lock=None) -> dict:
    """vc(StreamVC, 기본 모델 + 그 사람 참조)의 mel_ref·style 을 target(그 사람 ECAPA 평균) 쪽으로 고친다.
    설정은 실험에서 고른 값 (scripts/ref_tune_exp.py 기본값과 같음).
    lock: 실시간 변환과 모델을 같이 쓸 때(서버 안에서 맞추기) 한 번 고칠 때마다 잡는 GPU 자물쇠."""
    import contextlib
    import torch
    lock = lock or contextlib.nullcontext()
    if vc.device.type != "cuda":
        raise RuntimeError("참조 조절은 GPU 에서만 돌려요")
    D = _Diff(vc)
    mel0, st0, prompt = vc.mel_ref.detach().float(), vc.style.detach().float(), vc.prompt.detach()
    cent = torch.tensor(np.asarray(target, np.float32) / (np.linalg.norm(target) + 1e-9), device=vc.device)
    srcs = [torch.from_numpy(y).to(vc.device) for y in practice_sources(vc.sr)]
    with lock:
        conds = [D.cond(y) for y in srcs]

    def fixed_score(mel, st):          # 고정 구간·고정 무작위값: 조절 전후 비교용
        cs = []
        with torch.no_grad(), lock:
            for i, c in enumerate(conds):
                L = c.size(1)
                w_ = c[:, max((L - seg) // 2, 0):][:, :seg]
                g = torch.Generator(device=vc.device).manual_seed(1000 + i)
                z = torch.randn(1, 80, mel.size(-1) + w_.size(1), device=vc.device, generator=g)
                cs.append(float(D.emb(D.wave(prompt, w_, mel, st, 10, z, grad=False)) @ cent))
        return float(np.mean(cs))

    rng = np.random.default_rng(seed)
    pool = []
    for c in conds:                    # 문장마다 무작위 3초 구간 6개
        L = c.size(1)
        for _ in range(6):
            s = int(rng.integers(0, max(L - seg, 1)))
            pool.append(c[:, s:s + seg])
    before = fixed_score(mel0, st0)
    dm = torch.zeros_like(mel0, requires_grad=True)
    ds = torch.zeros_like(st0, requires_grad=True)
    s_scale = float(st0.square().mean())
    opt = torch.optim.Adam([dm] + ([ds] if tune_style else []), lr=lr)
    torch.manual_seed(1234 + seed)
    torch.cuda.synchronize()
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        cos = 0.0
        with lock:
            for _ in range(bs):            # 구간마다 따로 역전파 (메모리 절약)
                c = pool[int(rng.integers(len(pool)))]
                z = torch.randn(1, 80, mel0.size(-1) + c.size(1), device=vc.device)
                sim = D.emb(D.wave(prompt, c, mel0 + dm, st0 + ds, steps, z)) @ cent
                (-sim / bs).backward()
                cos += float(sim) / bs
            reg = lam * (dm.square().mean() + (ds.square().mean() / s_scale if tune_style else 0.0))
            reg.backward()
            opt.step()
        if it % 30 == 0 or it == iters - 1:
            log(f"[tune] {it:3d}/{iters} 연습 코사인 {cos:.3f} · 참조 변화 {float(dm.detach().square().mean().sqrt()) * 20 / np.log(10):.2f} dB")
    torch.cuda.synchronize()
    took = time.time() - t0
    mel, st = (mel0 + dm).detach(), (st0 + ds).detach()
    after = fixed_score(mel, st)
    vc.mel_ref, vc.style = mel.to(vc.mel_ref.dtype), st.to(vc.style.dtype)
    info = {"took_s": round(took, 1), "before": round(before * 100, 1), "after": round(after * 100, 1),
            "iters": iters, "mel_change_db": round(float(dm.detach().square().mean().sqrt() * 20 / np.log(10)), 2),
            "style_change_rel": round(float(ds.detach().norm() / st0.norm()), 3)}
    log(f"[tune] 끝 {took:.0f}초 · 연습 문장 닮은 정도 {info['before']} → {info['after']}")
    return info


def save(vc, path: str | Path, ref_path: str | Path, info: dict | None = None) -> None:
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 텐서·글자·보통 숫자만 저장: 불러올 때 안전 모드(weights_only)라서 numpy 숫자가 섞이면 거부됨
    info = json.loads(json.dumps(info or {}, default=float))
    torch.save({"mel_ref": vc.mel_ref.detach().float().cpu(), "style": vc.style.detach().float().cpu(),
                "ref_hash": _file_hash(ref_path), "max_prompt_length": float(vc.p.max_prompt_length),
                "info": info, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, str(path))


def load(vc, path: str | Path, ref_path: str | Path) -> bool:
    """조절해 둔 값을 vc 에 적용. 참조 음성이나 길이가 바뀌었으면(녹음을 다시 함) 적용하지 않고 False."""
    import torch
    try:
        d = torch.load(str(path), map_location="cpu", weights_only=True)   # 안전 모드: 텐서·기본 자료형만
        if d.get("ref_hash") != _file_hash(ref_path) or tuple(d["mel_ref"].shape) != tuple(vc.mel_ref.shape):
            print(f"[tune] 참조 음성이 바뀌어서 조절값을 쓰지 않아요: {path}", flush=True)
            return False
        vc.mel_ref = d["mel_ref"].to(vc.device, vc.mel_ref.dtype)
        vc.style = d["style"].to(vc.device, vc.style.dtype)
        return True
    except Exception as e:
        print(f"[tune] 조절값 불러오기 실패 {path}: {e!r}", flush=True)
        return False
