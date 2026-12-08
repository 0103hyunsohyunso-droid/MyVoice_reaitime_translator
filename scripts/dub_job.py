"""(앱 서버 app/dub_jobs.py 가 따로 띄움) 영상 더빙 작업 하나.

  python scripts/dub_job.py <작업 폴더>
  읽음: job.json (video · lang)   쓰기: status.json (단계 · 몇 개 중 몇 개) · out/ (pipeline/dub.run 결과) · result.json (앱에 보여 줄 요약)
끝나면 큰 중간 파일(wav)은 지우고, 사람별 소리는 m4a 로 줄인다 (1시간 영상이면 wav 로 사람마다 수백 MB)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _write(p: Path, obj) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(p)


def slim(out: Path) -> None:
    """앱에 필요한 것만 남김: dubbed.mp4 · 자막 · lines.json · 사람별 소리(m4a)."""
    for f in sorted((out / "speakers").glob("*.wav")):
        m = f.with_suffix(".m4a")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(f), "-c:a", "aac", "-b:a", "96k", str(m)])
        if r.returncode == 0:
            f.unlink()
    for n in ("orig.wav", "vocals.wav", "rest.wav", "dub_mix.wav", "dub_voice.wav", "nonspeech.wav"):
        (out / n).unlink(missing_ok=True)
    shutil.rmtree(out / "lines", ignore_errors=True)


def friendly(e: BaseException) -> str:
    t = repr(e)
    if "GEMINI" in t or "API key" in t or "api_key" in t:
        return "통역(Gemini) 연결에 문제가 있어요. 서버의 Gemini 키를 확인해 주세요"
    if "CUDA out of memory" in t or "OutOfMemory" in t:
        return "서버 GPU 메모리가 모자라요. 잠시 뒤 다시 해 주세요"
    if "ffmpeg" in t:
        return "영상을 읽거나 만드는 중에 문제가 생겼어요 (영상 형식)"
    return "더빙하다가 문제가 생겼어요: " + t[:160]


def main():
    d = Path(sys.argv[1])
    job = json.loads((d / "job.json").read_text())
    last = {"t": 0.0, "stage": ""}

    def progress(stage, done=0, total=1):
        now = time.time()
        if stage == last["stage"] and now - last["t"] < 1.0 and done < total:   # 너무 자주 쓰지 않게
            return
        last.update(t=now, stage=stage)
        _write(d / "status.json", {"stage": stage, "done": done, "total": total, "t": now})

    def log(*a):
        print("[dub]", *a, flush=True)

    try:
        from pipeline import dub
        out = d / "out"
        res = dub.run(d / job["video"], out, target=job["lang"], log=log, progress=progress)
        slim(out)
        spk = []
        for s, info in sorted(res["speakers"].items(), key=lambda kv: int(kv[0])):
            files = {k: f"speakers/spk{s}_{k}.m4a" for k in ("track", "dub", "ref") if (out / f"speakers/spk{s}_{k}.m4a").exists()}
            spk.append({"id": int(s), **info, "files": files})
        lines = [{k: L.get(k) for k in ("start", "end", "spk", "text", "tr", "dub_at", "dub_s", "rate", "tr_long")}
                 for L in res["lines"]]
        _write(d / "result.json", {
            "seconds": res["seconds"], "target": res["target"], "times": res["times"], "speakers": spk, "lines": lines,
            "subs": [f for f in (f"subs_{res['target']}.vtt", "subs_ko.vtt") if (out / f).exists()],
            "note": "" if lines else "영상에서 말소리를 찾지 못해서 소리를 그대로 뒀어요"})
        _write(d / "status.json", {"stage": "done", "done": 1, "total": 1, "t": time.time()})
    except Exception as e:                               # noqa: BLE001 — 사용자에게 알려 주고 끝냄
        traceback.print_exc()
        _write(d / "status.json", {"stage": "error", "message": friendly(e), "t": time.time()})
        sys.exit(1)


if __name__ == "__main__":
    main()
