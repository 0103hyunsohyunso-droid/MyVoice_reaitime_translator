"""XTTS-v2 화자 맞춤 파인튜닝 (GPT 부분만 학습).

prep_corpus.py 가 만든 data/corpus/<이름>/train_*.csv 를 사용한다.
--minutes 로 학습 데이터 양을 제한할 수 있음 → 1/3/5/10/30분 모델 비교 실험용.
학습이 끝나면 바뀐 GPT 가중치만 fp16으로 저장 (≈0.88 GB):  models/ft_<태그>.pth
앱에서 쓰려면: MYVOICE_XTTS_FT=<그 파일> 환경변수 → pipeline/tts.py 가 기본 모델 위에 덮어씀.

중간 체크포인트(수 GB)는 --run_root (기본 ~/myvoice_runs, RunPod에서는 Pod를 끄면 지워지는 디스크)에 쌓인다.
학습이 끝나고 프로세스가 멈추면:  --export_only ~/myvoice_runs/<태그>  로 결과만 꺼내기.

실행 (4090 기준 10분 안쪽, 오래 걸리므로 백그라운드 권장):
  bash runpod/bg.sh ft_all python scripts/finetune_xtts.py --tag all --epochs 10
  python scripts/finetune_xtts.py --minutes 5 --epochs 15      # 데이터 양 비교 실험
"""
import argparse
import glob
import math
import os
import random
import shutil
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")

from pipeline import config, tts  # noqa: E402
from pipeline.corpus import corpus_dir, read_meta  # noqa: E402


def subset(corpus, minutes, run_dir, seed=0):
    """학습 문장을 무작위로 섞어 앞에서부터 minutes 분만큼만 사용 (한·영 비율은 자연스럽게 유지)."""
    import soundfile as sf
    rows = []
    for lg in ("ko", "en"):
        for r in read_meta(corpus / f"train_{lg}.csv"):
            r["lang"] = lg
            r["dur"] = sf.info(corpus / r["audio_file"]).duration
            rows.append(r)
    random.Random(seed).shuffle(rows)
    if minutes:
        keep, tot = [], 0.0
        for r in rows:
            if tot >= minutes * 60:
                break
            keep.append(r)
            tot += r["dur"]
        rows = keep
    run_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for lg in ("ko", "en"):
        part = [r for r in rows if r["lang"] == lg]
        if not part:
            continue
        name = f"train_{lg}.csv"
        with open(run_dir / name, "w", encoding="utf-8") as fh:
            fh.write("audio_file|text|speaker_name\n")
            for r in part:
                fh.write(f"{r['audio_file']}|{r['text']}|{r['speaker_name']}\n")
        out[lg] = (name, len(part), sum(r["dur"] for r in part) / 60)
    return out


def export(run_dir, save_dir, tag, meta=None):
    """가장 좋은(검증 손실 최소) 체크포인트 → GPT 가중치만 fp16으로 저장."""
    import torch
    run_dir = Path(run_dir)
    cands = sorted(glob.glob(str(run_dir / "**" / "best_model_*.pth"), recursive=True), key=os.path.getmtime) or \
        sorted(glob.glob(str(run_dir / "**" / "checkpoint_*.pth"), recursive=True), key=os.path.getmtime)
    sd = torch.load(cands[-1], map_location="cpu", weights_only=False)["model"]
    gpt = {k[len("xtts."):]: v.half() for k, v in sd.items() if k.startswith("xtts.gpt.")}
    os.makedirs(save_dir, exist_ok=True)
    dst = os.path.join(save_dir, f"ft_{tag}.pth")
    torch.save({"gpt": gpt, "src": os.path.basename(cands[-1]), **(meta or {})}, dst)
    print(f"[save] {dst}  ({os.path.getsize(dst) / 1e9:.2f} GB, GPT 텐서 {len(gpt)}개, {os.path.basename(cands[-1])})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="hyunseo")
    ap.add_argument("--corpus", default=None, help="기본: data/corpus/<name>")
    ap.add_argument("--minutes", type=float, default=0, help="0 = 전부 사용")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--run_root", default=str(config.RUN_DIR))
    ap.add_argument("--save_dir", default=str(config.MODEL_DIR))
    ap.add_argument("--export_only", default=None, help="학습 없이 이 실행 폴더의 best 체크포인트만 내보내기")
    a = ap.parse_args()
    if a.export_only:
        export(a.export_only, a.save_dir, a.tag or Path(a.export_only).name)
        return

    import torch
    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.configs.xtts_config import XttsAudioConfig
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig

    corpus = Path(a.corpus) if a.corpus else corpus_dir(a.name)
    tag = a.tag or (f"{a.minutes:g}m" if a.minutes else "all")
    run_dir = Path(a.run_root) / tag
    parts = subset(corpus, a.minutes, run_dir)
    for lg, (_, n, m) in parts.items():
        print(f"[data] {lg}: {n}문장 · {m:.1f}분")

    # coqui 'coqui' 형식은 csv 위치 기준으로 wav 경로를 찾으므로, 실행 폴더에 wavs 링크를 둔다
    if not (run_dir / "wavs").exists():
        os.symlink(corpus / "wavs", run_dir / "wavs")
    datasets = []
    for lg, (name, _, _) in parts.items():
        val = corpus / f"val_{lg}.csv"
        has_val = bool(read_meta(val))
        if has_val:
            shutil.copy(val, run_dir / f"val_{lg}.csv")
        datasets.append(BaseDatasetConfig(formatter="coqui", dataset_name=f"{a.name}_{lg}", path=str(run_dir),
                                          meta_file_train=name,
                                          meta_file_val=f"val_{lg}.csv" if has_val else "",
                                          language=lg))

    bf = tts.model_files()
    model_args = GPTArgs(
        max_conditioning_length=132300, min_conditioning_length=66150,  # 3~6초 참조
        max_wav_length=255995, max_text_length=200,
        mel_norm_file=bf["mel"], dvae_checkpoint=bf["dvae"], xtts_checkpoint=bf["ckpt"], tokenizer_file=bf["vocab"],
        gpt_num_audio_tokens=1026, gpt_start_audio_token=1024, gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True, gpt_use_perceiver_resampler=True,
    )
    audio = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    cfg = GPTTrainerConfig(
        output_path=str(run_dir), model_args=model_args, run_name=f"ft_{tag}", project_name="myvoice",
        dashboard_logger="tensorboard", audio=audio, epochs=a.epochs,
        batch_size=a.batch, batch_group_size=48, eval_batch_size=a.batch, num_loader_workers=0,
        eval_split_max_size=256, print_step=10, plot_step=100, log_model_step=100,
        save_step=100000, save_n_checkpoints=1, save_checkpoints=True, print_eval=False,
        optimizer="AdamW", optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=a.lr, lr_scheduler="MultiStepLR",
        lr_scheduler_params={"milestones": [10 ** 9], "gamma": 0.5, "last_epoch": -1},
        test_sentences=[], test_delay_epochs=10 ** 6, datasets=datasets,  # 학습 중 합성 테스트 생략
    )
    model = GPTTrainer.init_from_config(cfg)
    train_s, eval_s = load_tts_samples(cfg, eval_split=True, eval_split_max_size=256, eval_split_size=0.08)
    steps = math.ceil(len(train_s) / a.batch) * a.epochs
    print(f"[train] {len(train_s)}개 학습 · {len(eval_s)}개 검증 · 약 {steps} step")
    trainer = Trainer(TrainerArgs(restore_path=None, skip_train_epoch=False, start_with_eval=True,
                                  grad_accum_steps=a.grad_accum),
                      cfg, output_path=str(run_dir), model=model, train_samples=train_s, eval_samples=eval_s)
    trainer.fit()

    export(run_dir, a.save_dir, tag, {"minutes": a.minutes, "epochs": a.epochs, "parts": parts})
    os._exit(0)  # 학습 후 데이터로더/로거 스레드가 종료를 막는 경우가 있어 강제 종료


if __name__ == "__main__":
    main()
