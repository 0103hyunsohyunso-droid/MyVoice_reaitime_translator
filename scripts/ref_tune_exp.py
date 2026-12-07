"""'참조 조절'(모델은 그대로, 참조 스펙트로그램만 고치기) vs 학습(파인튜닝) 비교 실험 (Pod, GPU).

  PYTHONPATH=/workspace/myvoice python scripts/ref_tune_exp.py                 # 테스트 화자 10명, 방법 전부
  python scripts/ref_tune_exp.py --spk dev:2 --methods base,tune --tag dev      # 학습용(train) 화자로 설정 고르기
  python scripts/ref_tune_exp.py --summary                                      # 저장된 결과로 표만 다시
  python scripts/ref_tune_exp.py --spk zeroth_137,zeroth_126,zeroth_118 --listen /root/listen
      # 사람 귀 확인용: 실제 목소리 + base·ft·tune 변환 소리(영어 2문장)를 wav 로 (확인 끝나면 지울 것)
  python scripts/ref_tune_exp.py --spk panel --methods base,tune,ft,fttune --tag panel20
      # 여러 사람 시험대 (12-05): 한국어 10명(Zeroth test) + 영어 10명(EARS 나이·성별 고르게, VCTK 억양, Expresso)
      #   평온한 말투 녹음만 씀 (EARS 평소 낭독·자유 발화, Expresso default). 결과: logs/ref_tune/panel20/
      #   왜: 1순위가 '사람마다 평온한 목소리를 똑같이 흉내'(12-05 사용자) → 바꿀 때마다 모두에게 나아졌는지 확인

왜: scripts/param_probe.py 에서 Seed-VC 의 목소리를 정하는 건 '목소리 지문'(style, 192개)이 아니라
    참조 스펙트로그램(mel_ref)이었다 (다른 사람 쪽으로 당김: 지문만 9%, 참조 스펙트로그램 82%).
    → 모델 전체를 학습하는 대신 mel_ref 만 고쳐서 새 사용자 목소리에 맞출 수 있을까?

새 사용자 = Zeroth 은행의 test 화자 (학습·설정 고르기에 한 번도 안 쓴 사람). 사람마다
  - 앞쪽 녹음 1분 = '맞추기용' (방법이 쓸 수 있는 유일한 그 사람 목소리)
  - 나머지 약 6분 = '채점용' (방법은 절대 못 봄)
방법 (모두 같은 영어 5문장 T1_000~004 를 실시간 방식으로 변환, 문장마다 같은 무작위값)
  base   : 학습 없음. 참조 = 1분 녹음을 이어 붙인 앞 25초 (app.live._profile_ref 와 같은 방식)
  ft     : 지금 방식. 기본 Seed-VC 를 1분으로 500단계 학습 (pipeline.vc_train._train) + 같은 참조
  tune   : 참조 조절. mel_ref(+style) 를 경사로 고침:
             [참조 → DiT(오일러 6단계, CFG 그대로) → HiFT 보코더 → ECAPA] 를 미분해서
             '1분 녹음 ECAPA 평균'과의 코사인을 올리고, 처음 mel 에서 멀어지는 만큼 벌점(L2)
             연습 문장은 채점과 다른 영어 T1_005~009 의 3초 구간 (같은 문장으로 외우는 것 방지)
  dsp    : 사람 손잡이. 참조 소리의 음높이(반음 −2~+2) × 성도 길이(포먼트 0.92~1.08배, WORLD) 25칸 중
           1분 녹음에 가장 가까운 칸 (고를 때도 T1_005~009, 1분 녹음만 씀)
  fttune : ft 모델 위에서 tune (효과가 더해지는지)
  near / near_dsp / near_tune : '가장 가까운 목소리에서 출발' 아이디어 — 참조를 본인 녹음 대신
           은행 train 화자 105명 중 1분 녹음과 ECAPA 가 가장 가까운 사람의 25초로 두고, 그대로 / 손잡이 / 참조 조절
채점: 변환 결과와 '채점용 6분' 평균의 코사인×100
  ECAPA = 주 지표 (단, tune 은 ECAPA 로 직접 최적화했으므로 '지표 속이기' 위험이 있다)
  WavLM-SV = 최적화에 한 번도 안 쓴 다른 화자 인식 모델 → tune 의 이득이 진짜인지 확인하는 용도
기준점: 본인 실제 녹음끼리(최대치 쪽) · 다른 사람에 맞춘 변환 결과(남 수준) · 변환 전 영어 원본(바닥)
알아듣기: 변환 결과를 Whisper 로 받아 적어 Gemini 영어 문장과 단어 오류율(WER) — 참조를 고치다 발음이 뭉개지는지 확인

목소리 녹음은 생체 정보: 변환 결과 소리는 저장하지 않고(점수만 저장), 임시 폴더(TMP)는 끝나면 지운다.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BANK_ROOT = ROOT / "data" / "bank"
BANK = BANK_ROOT / "zeroth"
SRC_DIR = ROOT / "out" / "s2st" / "gemini_live"
EVAL_SRC = sorted(SRC_DIR.glob("T1_*.wav"))[:5]          # 채점용 영어 (vc_train 과 같음)
OPT_SRC = sorted(SRC_DIR.glob("T1_*.wav"))[5:10]         # 맞추기·고르기용 영어 (채점과 겹치지 않게)
TMP = Path(os.getenv("REFTUNE_TMP", "/root/reftune_tmp"))
OUT = ROOT / "logs" / "ref_tune"
SR = 22050
TUNE_S = 60.0
REF_S = 25.0
METHODS = ("base", "tune", "dsp", "ft", "fttune", "near", "near_dsp", "near_tune")
HELD_MAX_S = 360.0       # 채점용은 사람당 최대 6분 (Zeroth 와 같은 수준, 긴 영어 자료도 시간이 같게)

# 여러 사람 시험대: 화자 → 설명. 맞추기·채점 모두 평온한 말투 녹음만 (NEUTRAL_STYLES)
PANEL = {
    **{f"zeroth_{i}": "한국어" for i in (104, 105, 112, 118, 121, 126, 132, 137, 147, 149)},
    "ears_p004": "영어 남 18-25", "ears_p003": "영어 여 26-35", "ears_p007": "영어 남 36-45",
    "ears_p002": "영어 여 46-55", "ears_p065": "영어 남 56-65", "ears_p021": "영어 여 66-75",
    "vctk_p237": "영어 남 22 스코틀랜드", "vctk_p248": "영어 여 23 인도", "vctk_p311": "영어 남 21 미국",
    "expresso_ex02": "영어 여 (Expresso)",
}
NEUTRAL_STYLES = {"", "rainbow", "sentences", "default"}     # EARS 낭독(평소 읽기만, clips_of) · Expresso 평소
_neutral_cache: dict = {}


def spk_dir(name: str) -> Path:
    """'zeroth_105' · 'ears_p004' · 'expresso_ex02' → data/bank/<자료>/<화자>."""
    return BANK_ROOT / name.split("_")[0] / name


def clips_of(spk: Path) -> list[Path]:
    """화자의 평온한 말투 녹음 (wav·flac). clips.csv 가 있는 자료는 style·emotion 으로 거름."""
    files = sorted([*spk.glob("*.wav"), *spk.glob("*.flac")])
    csvp = spk.parent / "clips.csv"
    if not csvp.exists():
        return files
    if csvp not in _neutral_cache:
        import csv
        _neutral_cache[csvp] = {r["file"] for r in csv.DictReader(open(csvp, encoding="utf-8"))
                                if r["style"] in NEUTRAL_STYLES and r["emotion"] in ("", "default", "neutral")}
    ok = _neutral_cache[csvp]
    out = [f for f in files if f"{spk.name}/{f.name}" in ok]
    if spk.parent.name == "ears":     # EARS 낭독은 같은 글을 속삭임·빠르게·높게… 로도 읽음 → 평소(regular)·자유 발화만
        out = [f for f in out if "_regular" in f.stem] + [f for f in files if f.stem.startswith("freeform_speech")]
    return out


# ---------------------------------------------------------------- 데이터
def split_clips(spk: Path):
    import soundfile as sf
    clips = clips_of(spk)
    tune, tot = [], 0.0
    for c in clips:
        if tot >= TUNE_S:
            break
        tune.append(c)
        tot += sf.info(c).duration
    held, ht = [], 0.0
    for c in clips:
        if c in tune or ht >= HELD_MAX_S:
            continue
        held.append(c)
        ht += sf.info(c).duration
    return tune, held, tot


def make_ref(clips, out: Path) -> str:
    """app.live._profile_ref 와 같은 방식: 앞뒤 무음 자르고 0.15초 쉼으로 이어 붙여 최대 25초."""
    import librosa
    import soundfile as sf
    ys, tot = [], 0.0
    for c in clips:
        y, _ = librosa.load(c, sr=SR)
        y, _ = librosa.effects.trim(y, top_db=35)
        ys += [y, np.zeros(int(0.15 * SR), np.float32)]
        tot += len(y) / SR
        if tot >= REF_S:
            break
    sf.write(out, np.concatenate(ys)[: int(REF_S * SR)], SR)
    return str(out)


def wer(hyp: str, ref: str) -> float:
    import re
    norm = lambda t: re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()
    h, r = norm(hyp), norm(ref)
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        row = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = row
    return prev[-1] / max(len(r), 1)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------- 실험실 (모델 한 번만 올림)
class Lab:
    def __init__(self, a):
        import librosa
        import soundfile as sf
        import torch
        from pipeline import speaker_verify as SV
        from pipeline.vc_stream import StreamVC, VCParams
        self.a, self.torch, self.SV = a, torch, SV
        sd = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))
        self.base_ck = str(next((sd / "checkpoints" / "models--Plachta--Seed-VC" / "snapshots").glob("*/DiT_uvit_tat_xlsr_ema.pth")))
        self.base_cfg = str(sd / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml")
        self.p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25, extra_time=2.0, out_gain=0.7)
        TMP.mkdir(parents=True, exist_ok=True)
        warm = make_ref(sorted(next(p for p in BANK.iterdir() if p.is_dir()).glob("*.wav"))[:3], TMP / "warm_ref.wav")
        self.vc = StreamVC(self.base_ck, self.base_cfg, warm, params=self.p)
        self.shared = (self.vc.device, self.vc.semantic_fn, self.vc.vocoder, self.vc.campplus, self.vc.to_mel, self.vc.mel_args)
        self.dev = self.vc.device
        self.init = a.base_ck or None                 # 다른 기본 모델(예: 나이 든 목소리로 이어 학습)에서 출발
        if self.init:
            from pipeline.vc_stream import load_dit
            dit = load_dit(self.init, self.base_cfg, self.dev)
            self.vc = StreamVC(self.init, self.base_cfg, warm, params=self.p, models=(dit, *self.shared[1:]))
        for m in [self.vc.vocoder, self.vc.campplus, *self.vc.model.values()]:
            m.requires_grad_(False)
        self.eval_src = [sf.read(s, dtype="float32") for s in EVAL_SRC]
        tj = json.loads((SRC_DIR / "timings.json").read_text())
        self.eval_txt = [tj[s.stem]["text_out"] for s in EVAL_SRC]
        from pipeline import stt
        self.stt = stt
        self.src_wer = round(float(np.mean([wer(stt.transcribe(librosa.resample(y, orig_sr=sr, target_sr=16000), lang="en"), t)
                                            for (y, sr), t in zip(self.eval_src, self.eval_txt)])) * 100, 1)
        SV.emb_ecapa((np.random.default_rng(0).standard_normal(16000) * 1e-2).astype(np.float32))   # 모델 올리기
        self.ecapa = SV._m["ecapa"]
        for m in self.ecapa.mods.values():
            m.requires_grad_(False)
        # 연습 문장: 앞뒤 무음 자르고 발음 특징(XLSR)을 문장 통째로 한 번 계산해 둠
        self.opt = []
        for s in OPT_SRC:
            y, sr = sf.read(s, dtype="float32")
            y = librosa.resample(librosa.effects.trim(y, top_db=35)[0], orig_sr=sr, target_sr=SR)
            self.opt.append(torch.from_numpy(y).to(self.dev))
        self.src_emb = {"ecapa": [unit(SV.emb_ecapa(librosa.resample(y, orig_sr=sr, target_sr=16000))) for y, sr in self.eval_src],
                        "wavlm": [unit(SV.emb_wavlm(librosa.resample(y, orig_sr=sr, target_sr=16000))) for y, sr in self.eval_src]}

    # ---- 채점: 실시간 방식 변환 → ECAPA·WavLM 임베딩 (길이 1)
    def stream_embs(self, vc) -> dict:
        import librosa
        torch = self.torch
        out = {"ecapa": [], "wavlm": [], "wer": []}
        for (y, sr), txt in zip(self.eval_src, self.eval_txt):
            torch.manual_seed(0)
            vc.reset()
            o = np.concatenate([vc.push(y[i:i + sr // 10], sr) for i in range(0, len(y), sr // 10)] + [vc.flush()])
            o16 = librosa.resample(o, orig_sr=vc.sr, target_sr=16000)
            out["ecapa"].append(unit(self.SV.emb_ecapa(o16)))
            out["wavlm"].append(unit(self.SV.emb_wavlm(o16)))
            out["wer"].append(wer(self.stt.transcribe(o16, lang="en"), txt))
        return out

    @staticmethod
    def score(embs: dict, cent: dict) -> dict:
        out = {k: round(float(np.mean([e @ cent[k] for e in embs[k]])) * 100, 1) for k in ("ecapa", "wavlm")}
        if "wer" in embs:
            out["wer"] = round(float(np.mean(embs["wer"])) * 100, 1)
        return out

    # ---- 미분 가능한 변환 (오프라인 한 번에: 참조 + 3초 구간)
    def cond_of(self, model, y22):
        import torchaudio
        torch = self.torch
        with torch.no_grad():
            w16 = torchaudio.functional.resample(y22, SR, 16000)
            s = self.vc.semantic_fn(w16.unsqueeze(0))
            n = int(len(y22) // self.vc.hop)
            return model.length_regulator(s, ylens=torch.LongTensor([n]).to(self.dev), n_quantizers=3, f0=None)[0]

    def gen_wave(self, model, prompt, cond, mel_ref, style, steps, noise, grad=True):
        """DiT 오일러 풀이(seed-vc solve_euler 와 같은 식, CFG 0.7) → HiFT. inference_mode 없이 → 미분 가능."""
        import torch.utils.checkpoint as cp
        torch = self.torch
        est, r = model.cfm.estimator, self.p.inference_cfg_rate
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
        return self.vc.vocoder(x[..., P:].float()).squeeze(0)       # (N,) 22050 Hz

    def ecapa_t(self, w22):
        import torchaudio
        torch = self.torch
        w16 = torchaudio.functional.resample(w22, SR, 16000).unsqueeze(0)
        lens = torch.ones(1, device=self.dev)
        f = self.ecapa.mods.compute_features(w16)
        f = self.ecapa.mods.mean_var_norm(f, lens)
        e = self.ecapa.mods.embedding_model(f, lens).reshape(-1)
        return e / e.norm()

    def windows(self, model, seg, n_per=1, rng=None):
        """연습 문장에서 seg 프레임 구간 고르기. rng 없으면 문장 가운데 고정 구간."""
        out = []
        for y in self.opt:
            c = self.cond_of(model, y)
            L = c.size(1)
            for _ in range(n_per):
                s = (L - seg) // 2 if rng is None else int(rng.integers(0, max(L - seg, 1)))
                out.append(c[:, s:s + seg])
        return out

    def qobj(self, model, prompt, mel_ref, style, wins, cent_t, steps=10):
        """고정 구간·고정 무작위값으로 '1분 녹음과 얼마나 닮았나'(ECAPA 코사인) — 고르기·기록용."""
        torch = self.torch
        cs = []
        with torch.no_grad():
            for i, c in enumerate(wins):
                g = torch.Generator(device=self.dev).manual_seed(1000 + i)
                z = torch.randn(1, 80, mel_ref.size(-1) + c.size(1), device=self.dev, generator=g)
                w = self.gen_wave(model, prompt, c, mel_ref, style, steps, z, grad=False)
                cs.append(float(self.ecapa_t(w) @ cent_t))
        return float(np.mean(cs))

    # ---- 방법 3: 참조 조절
    def tune(self, vc, cent_tune, log):
        torch, a = self.torch, self.a
        model = vc.model
        mel0, st0, prompt = vc.mel_ref.detach().float(), vc.style.detach().float(), vc.prompt.detach()
        cent_t = torch.tensor(cent_tune, dtype=torch.float32, device=self.dev)
        fixed = self.windows(model, a.seg)
        before = self.qobj(model, prompt, mel0, st0, fixed, cent_t)
        dm = torch.zeros_like(mel0, requires_grad=True)
        ds = torch.zeros_like(st0, requires_grad=True)
        s_scale = float(st0.square().mean())
        params = [dm] + ([ds] if a.tune_style else [])
        opt = torch.optim.Adam(params, lr=a.lr)
        rng = np.random.default_rng(0)
        torch.manual_seed(1234)
        pool = self.windows(model, a.seg, n_per=6, rng=rng)
        torch.cuda.synchronize()
        t0 = time.time()
        hist = []
        for it in range(a.iters):
            opt.zero_grad()
            mel, st = mel0 + dm, st0 + ds
            cos = 0.0
            for _ in range(a.bs):
                c = pool[int(rng.integers(len(pool)))]
                z = torch.randn(1, 80, mel0.size(-1) + c.size(1), device=self.dev)
                w = self.gen_wave(model, prompt, c, mel, st, a.opt_steps, z)
                sim = self.ecapa_t(w) @ cent_t
                (-sim / a.bs).backward(retain_graph=False)
                cos += float(sim) / a.bs
                mel, st = mel0 + dm, st0 + ds          # 그래프 새로 (구간마다 따로 역전파)
            reg = a.lam * (dm.square().mean() + (ds.square().mean() / s_scale if a.tune_style else 0.0))
            reg.backward()
            opt.step()
            if it % 20 == 0 or it == a.iters - 1:
                rms = float(dm.detach().square().mean().sqrt())
                hist.append({"it": it, "cos": round(cos, 3), "mel_rms_db": round(rms * 20 / np.log(10), 2)})
                log(f"    [tune] {it:3d}/{a.iters} 연습 코사인 {cos:.3f} · mel 변화 {rms * 20 / np.log(10):.2f} dB")
        torch.cuda.synchronize()
        took = time.time() - t0
        mel, st = (mel0 + dm).detach(), (st0 + ds).detach()
        after = self.qobj(model, prompt, mel, st, fixed, cent_t)
        vc.mel_ref, vc.style = mel.to(vc.mel_ref.dtype), st.to(vc.style.dtype)
        return {"prep_s": round(took, 1), "insample_before": round(before * 100, 1), "insample_after": round(after * 100, 1),
                "mel_change_db": hist[-1]["mel_rms_db"], "style_change_rel": round(float(ds.detach().norm() / st0.norm()), 3),
                "hist": hist}

    # ---- 방법 4: 음높이 × 포먼트 손잡이 (WORLD)
    def dsp(self, vc, ref_path, cent_tune, work: Path, log):
        import librosa
        import pyworld as pw
        import soundfile as sf
        torch = self.torch
        cent_t = torch.tensor(cent_tune, dtype=torch.float32, device=self.dev)
        t0 = time.time()
        y, _ = librosa.load(ref_path, sr=SR)
        x = y.astype(np.float64)
        f0, tt = pw.dio(x, SR, f0_floor=60, f0_ceil=500, frame_period=5.0)
        f0 = pw.stonemask(x, f0, tt, SR)
        sp = pw.cheaptrick(x, f0, tt, SR)
        ap = pw.d4c(x, f0, tt, SR)
        n = sp.shape[1]
        grid = []
        wins = None
        for semi, alpha in [(s_, a_) for s_ in self.a.semis for a_ in self.a.alphas] + [("resynth", 1.0)]:
                if semi == 0 and alpha == 1.0:
                    p = ref_path                          # 원래 참조 그대로 (재합성 잡음 없이)
                else:
                    if semi == "resynth":                 # 진단용: 손잡이 0 으로 WORLD 재합성만 (재합성 자체의 손해)
                        semi_v = 0
                    else:
                        semi_v = semi
                    idx = np.clip(np.arange(n) / alpha, 0, n - 1)
                    lo = np.floor(idx).astype(int)
                    hi = np.minimum(lo + 1, n - 1)
                    w = idx - lo
                    spw = sp[:, lo] * (1 - w) + sp[:, hi] * w
                    apw = ap[:, lo] * (1 - w) + ap[:, hi] * w
                    o = pw.synthesize(f0 * 2 ** (semi_v / 12), np.ascontiguousarray(spw), np.ascontiguousarray(apw), SR, 5.0)
                    o = o / (np.abs(o).max() + 1e-9) * np.abs(y).max()
                    p = str(work / f"dsp_{semi}_{alpha}.wav")
                    sf.write(p, o.astype(np.float32), SR)
                vc.set_reference(p)
                if wins is None:
                    wins = self.windows(vc.model, self.a.seg)
                q = self.qobj(vc.model, vc.prompt, vc.mel_ref.float(), vc.style.float(), wins, cent_t)
                grid.append({"semi": semi, "alpha": alpha, "insample": round(q * 100, 1), "path": p})
        rs = next(g for g in grid if g["semi"] == "resynth")
        grid = [g for g in grid if g is not rs]
        best = max(grid, key=lambda g: g["insample"])
        base = next(g for g in grid if g["semi"] == 0 and g["alpha"] == 1.0)
        vc.set_reference(best["path"])
        took = time.time() - t0
        log(f"    [dsp] 고른 칸: 음높이 {best['semi']:+}반음 · 포먼트 ×{best['alpha']} (1분 녹음 코사인 {base['insample']} → {best['insample']})")
        return {"prep_s": round(took, 1), "semi": best["semi"], "alpha": best["alpha"],
                "insample_before": base["insample"], "insample_after": best["insample"],
                "insample_resynth_only": rs["insample"],
                "grid": [{k: g[k] for k in ("semi", "alpha", "insample")} for g in grid]}


# ---------------------------------------------------------------- 가까운 목소리 찾기용 은행 목록
def bank_index(lab: Lab, log) -> dict:
    """train 화자마다 앞 6개 녹음의 ECAPA 평균 (TMP 에 저장해 두고 다시 씀)."""
    import librosa
    p = TMP / "bank_index.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    meta = json.loads((BANK / "meta.json").read_text())
    idx = {}
    for s in sorted(k for k, v in meta.items() if v["split"] == "train"):
        cs = sorted((BANK / s).glob("*.wav"))[:6]
        idx[s] = unit(np.mean([unit(lab.SV.emb_ecapa(librosa.load(c, sr=16000)[0])) for c in cs], 0))
    np.savez(p, **idx)
    log(f"[bank] train 화자 {len(idx)}명 목록 만듦")
    return idx


# ---------------------------------------------------------------- 화자 하나
def run_speaker(lab: Lab, spk: Path, methods, out_dir: Path, log):
    import librosa
    import soundfile as sf
    from pipeline.vc_stream import StreamVC, load_dit
    SV, torch = lab.SV, lab.torch
    res_p = out_dir / f"{spk.name}.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {"spk": spk.name, "methods": {}}
    todo = [m for m in methods if m not in res["methods"]]
    if not todo:
        log(f"[{spk.name}] 이미 끝남 → 건너뜀")
        return res
    work = TMP / spk.name
    work.mkdir(parents=True, exist_ok=True)
    tune, held, tune_s = split_clips(spk)
    ref = make_ref(tune, work / "ref.wav")

    def embs(clips):
        """녹음마다 임베딩. 15초 넘는 녹음(EARS 자유 발화는 몇 분)은 10초 조각마다 — WavLM 은 길이 제곱만큼
        GPU 메모리를 써서 긴 녹음을 통째로 넣으면 넘침 (12-05 ears_p004 에서 3.5 GB 더 달라다 멈춤)."""
        out = {"ecapa": [], "wavlm": []}
        for c in clips:
            y, _ = librosa.load(c, sr=16000)
            parts = [y] if len(y) <= 15 * 16000 else [y[i:i + 10 * 16000] for i in range(0, len(y) - 3 * 16000, 10 * 16000)]
            for q in parts:
                out["ecapa"].append(unit(SV.emb_ecapa(q)))
                out["wavlm"].append(unit(SV.emb_wavlm(q)))
        return out
    eh, et = embs(held), embs(tune)
    cent = {k: unit(np.mean(eh[k], 0)) for k in eh}
    cent_tune = unit(np.mean(et["ecapa"], 0))
    loo = {k: round(float(np.mean([e @ unit(np.sum(eh[k], 0) - e) for e in eh[k]])) * 100, 1) for k in eh}
    np.savez(work / "cent.npz", **{f"cent_{k}": v for k, v in cent.items()})
    res.update(tune_s=round(tune_s, 1), n_tune=len(tune), n_held=len(held),
               held_s=round(sum(sf.info(c).duration for c in held), 1),
               anchors={"self_real": loo, "source_unconverted": lab.score(lab.src_emb, cent)}, src_wer=lab.src_wer)
    log(f"[{spk.name}] 맞추기용 {len(tune)}개 {tune_s:.0f}초 · 채점용 {len(held)}개 · "
        f"본인 실제 녹음끼리 ECAPA {loo['ecapa']} · 변환 전 영어 {res['anchors']['source_unconverted']['ecapa']}")

    def record(name, vc, extra):
        e = lab.stream_embs(vc)
        np.savez(work / f"emb_{name}.npz", ecapa=np.array(e["ecapa"]), wavlm=np.array(e["wavlm"]))   # 남 수준 계산용 (TMP, 끝나면 지움)
        sc = lab.score(e, cent)
        res["methods"][name] = {**sc, **extra}
        res_p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"[{spk.name}] {name:9s} ECAPA {sc['ecapa']:5.1f} · WavLM {sc['wavlm']:5.1f} · WER {sc.get('wer')}% · 준비 {extra.get('prep_s', 0)}초")

    vc = lab.vc
    if "base" in todo:
        t0 = time.time()
        vc.set_reference(ref)
        record("base", vc, {"prep_s": round(time.time() - t0, 1), "store_mb": round(os.path.getsize(ref) / 1e6, 2)})
    if "tune" in todo:
        vc.set_reference(ref)
        info = lab.tune(vc, cent_tune, log)
        record("tune", vc, {**info, "store_mb": round(os.path.getsize(ref) / 1e6 + vc.mel_ref.numel() * 2 / 1e6, 2)})
    if "dsp" in todo:
        info = lab.dsp(vc, ref, cent_tune, work, log)
        record("dsp", vc, {**info, "store_mb": round(os.path.getsize(ref) / 1e6, 2)})
    if "ft" in todo or "fttune" in todo:
        from pipeline.vc_train import _train
        data = work / "ft_data"
        data.mkdir(exist_ok=True)
        for c in tune:
            shutil.copy(c, data / c.name)
        run = f"reftune_{spk.name}_{int(time.time())}"
        t0 = time.time()
        run_dir = _train(data, run, lab.a.ft_steps, init=lab.init)
        ft_s = time.time() - t0
        gc.collect()
        torch.cuda.empty_cache()
        try:
            ck = run_dir / "ft_model.pth"
            dit = load_dit(str(ck), str(run_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"), lab.dev)
            for m in dit.values():
                m.requires_grad_(False)
            fvc = StreamVC(str(ck), lab.base_cfg, ref, params=lab.p, models=(dit, *lab.shared[1:]))
            store = round(os.path.getsize(ck) / 1e6 + os.path.getsize(ref) / 1e6, 1)
            if "ft" in todo:
                record("ft", fvc, {"prep_s": round(ft_s, 1), "store_mb": store})
            if "fttune" in todo:
                fvc.set_reference(ref)
                info = lab.tune(fvc, cent_tune, log)
                record("fttune", fvc, {**info, "prep_s": round(ft_s + info["prep_s"], 1), "store_mb": store + 0.34})
            del fvc, dit
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)            # 학습 결과 약 400 MB 는 남기지 않음
            shutil.rmtree(data, ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()
    if any(m.startswith("near") for m in todo):
        idx = bank_index(lab, log)
        names = [k for k in idx if k != spk.name]                   # (설정 고르기용 train 화자일 때 자기 자신 빼기)
        sims = np.array([idx[k] @ cent_tune for k in names])
        nb = names[int(sims.argmax())]
        near_ref = make_ref(split_clips(BANK / nb)[0], work / "near_ref.wav")
        nb_info = {"near_spk": nb, "near_cos": round(float(sims.max()) * 100, 1)}
        log(f"[{spk.name}] 가장 가까운 은행 목소리: {nb} (1분 녹음과 ECAPA {nb_info['near_cos']}, 105명 중앙값 {np.median(sims) * 100:.1f})")
        if "near" in todo:
            vc.set_reference(near_ref)
            record("near", vc, {**nb_info, "prep_s": 0.0, "store_mb": 0.0})
        if "near_dsp" in todo:
            info = lab.dsp(vc, near_ref, cent_tune, work, log)
            record("near_dsp", vc, {**nb_info, **info, "store_mb": 0.0})
        if "near_tune" in todo:
            vc.set_reference(near_ref)
            info = lab.tune(vc, cent_tune, log)
            record("near_tune", vc, {**nb_info, **info, "store_mb": round(vc.mel_ref.numel() * 2 / 1e6, 2)})
    for p in work.glob("dsp_*.wav"):
        p.unlink()
    return res


# ---------------------------------------------------------------- 사람 귀 확인용 소리
def listen(lab: Lab, spk: Path, out_root: Path, log, n_sent: int = 2, methods=METHODS):
    """실제 목소리(채점용 녹음 중 하나) + base · tune · ft · fttune 변환 결과(채점용 영어 n_sent 문장 이어 붙임)."""
    import librosa
    import soundfile as sf
    from pipeline.vc_stream import StreamVC, load_dit
    from pipeline.vc_train import _train
    torch = lab.torch
    work = TMP / spk.name
    work.mkdir(parents=True, exist_ok=True)
    d = out_root / spk.name
    d.mkdir(parents=True, exist_ok=True)
    tune, held, _ = split_clips(spk)
    ref = make_ref(tune, work / "ref.wav")
    cent_tune = unit(np.mean([unit(lab.SV.emb_ecapa(librosa.load(c, sr=16000)[0])) for c in tune], 0))
    y, _ = librosa.load(held[0], sr=SR)
    sf.write(d / "real.wav", librosa.effects.trim(y, top_db=35)[0][: 10 * SR], SR)

    def save(name, vc):
        parts = []
        for ys, sr in lab.eval_src[:n_sent]:
            torch.manual_seed(0)
            vc.reset()
            o = np.concatenate([vc.push(ys[i:i + sr // 10], sr) for i in range(0, len(ys), sr // 10)] + [vc.flush()])
            parts += [librosa.effects.trim(o, top_db=40)[0], np.zeros(int(0.6 * vc.sr), np.float32)]
        sf.write(d / f"{name}.wav", np.concatenate(parts), vc.sr)
        log(f"[listen] {spk.name} {name} 저장")

    vc = lab.vc
    if "base" in methods:
        vc.set_reference(ref)
        save("base", vc)
    if "tune" in methods:
        vc.set_reference(ref)
        lab.tune(vc, cent_tune, log)
        save("tune", vc)
    if "ft" not in methods and "fttune" not in methods:
        shutil.rmtree(work, ignore_errors=True)
        return
    data = work / "ft_data"
    data.mkdir(exist_ok=True)
    for c in tune:
        shutil.copy(c, data / c.name)
    run_dir = _train(data, f"reftune_listen_{spk.name}_{int(time.time())}", lab.a.ft_steps, init=lab.init)
    try:
        ck = run_dir / "ft_model.pth"
        dit = load_dit(str(ck), str(run_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"), lab.dev)
        fvc = StreamVC(str(ck), lab.base_cfg, ref, params=lab.p, models=(dit, *lab.shared[1:]))
        save("ft", fvc)
        for m in dit.values():
            m.requires_grad_(False)
        fvc.set_reference(ref)
        lab.tune(fvc, cent_tune, log)                 # 학습 + 참조 조절 (12-05 시험대에서 WavLM 이 가장 높았음)
        save("fttune", fvc)
        del fvc, dit
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        shutil.rmtree(data, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- 요약 표
def summarize(out_dir: Path, log):
    rs = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))
          if p.stem not in ("summary", "speakers_all")]
    if not rs:
        log("결과 없음")
        return
    # '남 수준': 다른 사람에게 맞춘 base 변환 결과가 이 사람 채점용 평균과 얼마나 가까운지
    cents, base = {}, {}
    for r in rs:
        w = TMP / r["spk"]
        if (w / "cent.npz").exists() and (w / "emb_base.npz").exists():
            c = np.load(w / "cent.npz")
            cents[r["spk"]] = {k: c[f"cent_{k}"] for k in ("ecapa", "wavlm")}
            b = np.load(w / "emb_base.npz")
            base[r["spk"]] = {k: b[k] for k in ("ecapa", "wavlm")}
    for r in rs:
        a = r["spk"]
        if a in cents and len(base) > 1:
            r["anchors"]["stranger_converted"] = {
                k: round(float(np.mean([np.mean(base[b][k] @ cents[a][k]) for b in base if b != a])) * 100, 1)
                for k in ("ecapa", "wavlm")}
    names = [m for m in METHODS if any(m in r["methods"] for r in rs)]
    label = {"base": "1. 학습 없음 (1분 참조)", "ft": "2. 학습 500단계 (지금 방식)", "tune": "3. 참조 조절 (경사)",
             "dsp": "4. 음높이·포먼트 손잡이", "fttune": "2+3. 학습 + 참조 조절",
             "near": "5. 가장 가까운 은행 목소리", "near_dsp": "5+4. 가까운 목소리 + 손잡이",
             "near_tune": "5+3. 가까운 목소리 + 참조 조절"}
    summ = {"n_speakers": len(rs), "speakers": [r["spk"] for r in rs], "methods": {}, "anchors": {}}
    for k in ("self_real", "stranger_converted", "source_unconverted"):
        vals = [r["anchors"][k] for r in rs if k in r.get("anchors", {})]
        if vals:
            summ["anchors"][k] = {m: round(float(np.mean([v[m] for v in vals])), 1) for m in ("ecapa", "wavlm")}
    lines = ["| 방법 | ECAPA 평균 (범위) | WavLM 평균 (범위) | base 대비 ECAPA | base 대비 WavLM | 단어 오류율 | 사람당 GPU 시간 | 사람당 저장 |",
             "|---|---|---|---|---|---|---|---|"]
    for m in names:
        rows = [r for r in rs if m in r["methods"]]
        e = [r["methods"][m]["ecapa"] for r in rows]
        w = [r["methods"][m]["wavlm"] for r in rows]
        d = [r["methods"][m]["ecapa"] - r["methods"]["base"]["ecapa"] for r in rows if "base" in r["methods"]]
        dw = [r["methods"][m]["wavlm"] - r["methods"]["base"]["wavlm"] for r in rows if "base" in r["methods"]]
        t = [r["methods"][m].get("prep_s", 0) for r in rows]
        s = [r["methods"][m].get("store_mb", 0) for r in rows]
        summ["methods"][m] = {"n": len(rows), "ecapa_mean": round(float(np.mean(e)), 1), "ecapa_min": min(e), "ecapa_max": max(e),
                              "wavlm_mean": round(float(np.mean(w)), 1), "wavlm_min": min(w), "wavlm_max": max(w),
                              "d_ecapa_mean": round(float(np.mean(d)), 1) if d else None,
                              "d_ecapa_wins": int(sum(x > 0 for x in d)),
                              "d_wavlm_mean": round(float(np.mean(dw)), 1) if dw else None,
                              "d_wavlm_wins": int(sum(x > 0 for x in dw)),
                              "wer_mean": round(float(np.mean([r["methods"][m].get("wer", np.nan) for r in rows])), 1),
                              "prep_s_mean": round(float(np.mean(t)), 1), "store_mb": round(float(np.mean(s)), 2)}
        S = summ["methods"][m]
        lines.append(f"| {label.get(m, m)} | {S['ecapa_mean']} ({S['ecapa_min']}~{S['ecapa_max']}) | "
                     f"{S['wavlm_mean']} ({S['wavlm_min']}~{S['wavlm_max']}) | "
                     f"{S['d_ecapa_mean']:+} ({S['d_ecapa_wins']}/{len(d)}명 ↑) | {S['d_wavlm_mean']:+} ({S['d_wavlm_wins']}/{len(dw)}명 ↑) | "
                     f"{S['wer_mean']}% | {S['prep_s_mean']}초 | {S['store_mb']} MB |")
    A = summ["anchors"]
    for k, nm in (("self_real", "기준: 본인 실제 녹음끼리"), ("stranger_converted", "기준: 남에게 맞춘 변환"),
                  ("source_unconverted", "기준: 변환 전 영어")):
        if k in A:
            lines.append(f"| {nm} | {A[k]['ecapa']} | {A[k]['wavlm']} | | | | | |")
    srcw = [r["src_wer"] for r in rs if "src_wer" in r]
    if srcw:
        lines.append(f"| 기준: 변환 전 영어의 단어 오류율 | | | | | {srcw[0]}% | | |")
    # 사람마다 (시험대): 어떤 사람에게 어떤 방법이 나았는지, 두 잣대가 같은 말을 하는지
    if len(rs) > 1:
        lines += ["", "| 화자 | 설명 | " + " | ".join(f"{m} ECAPA/WavLM" for m in names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for r in rs:
            cells = [f"{r['methods'][m]['ecapa']}/{r['methods'][m]['wavlm']}" if m in r["methods"] else "-" for m in names]
            lines.append(f"| {r['spk']} | {PANEL.get(r['spk'], '')} | " + " | ".join(cells) + " |")
        groups = {}
        for r in rs:
            g = PANEL.get(r["spk"], "기타").split()[0]
            groups.setdefault(g, []).append(r)
        summ["groups"] = {g: {m: {k: round(float(np.mean([r["methods"][m][k] for r in rr if m in r["methods"]])), 1)
                                  for k in ("ecapa", "wavlm")} for m in names if any(m in r["methods"] for r in rr)}
                          for g, rr in groups.items()}
    summ["table_md"] = "\n".join(lines)
    (out_dir / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "speakers_all.json").write_text(json.dumps(rs, ensure_ascii=False, indent=1), encoding="utf-8")
    log(summ["table_md"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spk", default="test", help="test | dev:N | panel | zeroth_105,ears_p004")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tag", default="", help="결과 하위 폴더 (설정 고르기용)")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seg", type=int, default=260, help="연습 구간 길이 (멜 프레임, 260 ≈ 3초)")
    ap.add_argument("--opt_steps", type=int, default=6)
    ap.add_argument("--tune_style", type=int, default=1)
    ap.add_argument("--ft_steps", type=int, default=500)
    ap.add_argument("--semis", default="-2,-1,0,1,2")
    ap.add_argument("--alphas", default="0.92,0.96,1.0,1.04,1.08")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--cleanup", action="store_true", help="임시 폴더(TMP) 지우기")
    ap.add_argument("--listen", default="", help="사람 귀 확인용 소리를 이 폴더에 만들기 (--spk 화자들)")
    ap.add_argument("--base-ck", default="", help="기본 Seed-VC 대신 쓸 가중치 (예: /root/aged_runs/aged_v1/ft_model.pth)")
    a = ap.parse_args()
    a.semis = [float(x) if "." in x else int(x) for x in a.semis.split(",")]
    a.alphas = [float(x) for x in a.alphas.split(",")]
    out_dir = OUT / a.tag if a.tag else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "run.log", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    if a.cleanup:
        shutil.rmtree(TMP, ignore_errors=True)
        log(f"임시 폴더 지움: {TMP}")
        return
    if a.summary:
        summarize(out_dir, log)
        return
    meta = json.loads((BANK / "meta.json").read_text())
    if a.spk == "test":
        spks = sorted(s for s, v in meta.items() if v["split"] == "test")
    elif a.spk.startswith("dev:"):
        tr = sorted(s for s, v in meta.items() if v["split"] == "train" and v["clips"] >= 30)
        spks = [tr[i] for i in np.random.default_rng(7).choice(len(tr), int(a.spk[4:]), replace=False)]
    elif a.spk == "panel":
        spks = list(PANEL)
    else:
        spks = a.spk.split(",")
    methods = [m for m in a.methods.split(",") if m]
    log(f"=== {time.strftime('%F %T')} 화자 {len(spks)}명 {spks} · 방법 {methods} · "
        f"tune(iters {a.iters}, lr {a.lr}, λ {a.lam}, bs {a.bs}, seg {a.seg}, 오일러 {a.opt_steps}, style {a.tune_style})")
    lab = Lab(a)
    if a.listen:
        for s in spks:
            listen(lab, spk_dir(s), Path(a.listen), log, methods=methods)
        shutil.rmtree(TMP, ignore_errors=True)
        log(f"[listen] 끝 → {a.listen} (확인 끝나면 지울 것)")
        return
    for s in spks:
        t0 = time.time()
        run_speaker(lab, spk_dir(s), methods, out_dir, log)
        log(f"[{s}] 끝 ({time.time() - t0:.0f}초)")
    summarize(out_dir, log)


if __name__ == "__main__":
    main()
