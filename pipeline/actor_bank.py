"""배우 목록 (12-08): 같은 드라마의 여러 장면을 더빙할 때, 장면마다 나온 사람을 목록의 배우와 맞춰 보고
그 배우의 목소리(참조 녹음 + 조절값)를 계속 쓴다.

왜: 장면마다 따로 하면 (1) 같은 배우 목소리가 장면마다 조금씩 다르고 (2) 조금만 말한 장면에선 참조가 짧아 덜 닮고
(3) 사람마다 목소리 조절(약 45초)을 장면마다 다시 한다. 목록이 있으면 참조가 장면을 건너 25초까지 모이고,
다 모인 뒤엔 조절값을 그대로 다시 쓴다 (조절을 건너뜀).

맞추기 (Bank.assign) — 12-08 드라마 5장면(대사로 붙인 정답) · 연습 장면 4개로 정한 기준
  0 말 빠르기(음절/초)가 RATE_MIN(2.7) 밑인 묶음은 '말이 아닌 것'(웃음·숨·노래·여러 사람이 섞인 조각)
     → 배우와 짝짓지도, 새 배우로 넣지도 않음 (3 의 붙이기만 됨)
     12-09: 이런 묶음 다섯이 1.2~2.4, 진짜 대사 묶음은 웃음이 많은 것도 3.0 이상 (보통 4.6~6.0).
     안 막았을 때 말 아닌 배우가 생기고 다른 장면의 말 아닌 묶음·웃음이 거기 붙었음 (잘못 붙음 4개 중 3개)
  1 목소리 높이가 PITCH_RATIO(1.7)배 넘게 다르면 다른 사람 (남녀: 보통 2배 안팎)
  2 목록 배우와 한 사람씩 짝(헝가리안): 닮은 정도(목소리 중심, ECAPA+WeSpeaker)가
     SURE(0.78) 이상          → 같은 배우 (match): 그 배우 목소리를 쓰고, 목록에도 이 장면을 더함
     MATCH(0.6)~SURE, 짧은 묶음 → 빌려 씀 (borrow): 이 장면에서 BORROW_MAX_S(15초) 밑으로 말해 자기 참조가 짧으니
                                그 배우 목소리를 쓰되, 목록은 안 바꿈 (다른 사람이었어도 목록이 안 더러워짐)
     MATCH~SURE, 긴 묶음       → 후보 (maybe): 이 장면 자기 목소리로 함 (참조가 넉넉해 빌릴 까닭이 없음). 목록에 '확인 필요'로만 적음
     같은 배우 다른 장면 0.60~0.90 · 다른 배우 대개 0.58 이하. 단 닮은 두 여배우(여배우 1~2)는 0.71~0.75 로
     같은 여배우 1끼리(0.63~0.76)보다 높게도 나와, 어떤 목소리 특징으로도 못 가름 → 애매한 구간은 위처럼 조심
  3 남은 묶음이 이 장면에서 이미 찾은(match·borrow) 배우와 ATTACH(0.5) 이상 닮으면 그 배우에 붙임
     (감정·술 취함으로 한 사람이 여러 묶음으로 나뉜 것). 붙은 묶음 소리는 목록 참조에 안 넣음
  4 그래도 남고, 말 같고, 후보가 아니고, NEW_MIN_S(6초) 이상 말했으면 새 배우 '배우 n' · 아니면 이 장면에서만 쓰는 목소리
  같은 사람이 둘로 나뉘면 (예: 우는 장면의 조각) merge 로 합침. 다른 사람이 붙는 것보다 덜 해로워서 그쪽으로 기움.

저장 (Pod: /workspace/actor_banks/<목록 이름> — Pod 을 꺼도 남음 · Mac: data/actor_banks — 저장소에 안 올림)
  bank.json   배우마다 이름 · 말한 시간 · 목소리 높이 · 나온 장면 · 참조 길이
  aN/cen.npy  목소리 중심 (말한 시간으로 가중한 합) · aN/ecapa.npy (조절 목표, 같은 식) · aN/ref.wav (참조, 최대 25초)
  aN/tune.pt  조절값 (참조가 바뀌면 다시 만듦)
  bank.json 과 중심은 더빙이 끝까지 된 장면만 적음 (pipeline/dub.run 마지막). 참조·조절값 파일은 목소리 준비 때 바로 씀.

실제 배우 목소리: 사용자가 넣은 영상을 더빙할 때만 쓰고, 실시간 통역 목소리로 쓰거나 공개하지 않는다. 언제든 지움.

  python -m pipeline.actor_bank list <목록>              배우들 보기
  python -m pipeline.actor_bank rename <목록> a1 주인공   이름 바꾸기
  python -m pipeline.actor_bank merge <목록> a5 a1        a5 를 a1 에 합침 (같은 배우가 둘로 나뉘었을 때)
  python -m pipeline.actor_bank delete <목록> [a3]        배우 하나 또는 목록 통째로 지움"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

MATCH = float(os.getenv("MYVOICE_ACTOR_MATCH", "0.6"))
SURE = float(os.getenv("MYVOICE_ACTOR_SURE", "0.78"))
BORROW_MAX_S = float(os.getenv("MYVOICE_ACTOR_BORROW_S", "15"))
ATTACH = float(os.getenv("MYVOICE_ACTOR_ATTACH", "0.5"))
RATE_MIN = float(os.getenv("MYVOICE_ACTOR_MIN_RATE", "2.7"))
PITCH_RATIO = 1.7
NEW_MIN_S = float(os.getenv("MYVOICE_ACTOR_NEW_S", "6.0"))
REF_MAX_S = 25.0
REF_FULL_S = 22.0          # 참조 파일이 이만큼 차면 더 안 바꿈 → 조절값을 그대로 다시 씀
SR_REF = 22050


def root() -> Path:
    if os.getenv("MYVOICE_ACTOR_DIR"):
        return Path(os.environ["MYVOICE_ACTOR_DIR"])
    if Path("/workspace").is_dir():
        return Path("/workspace/actor_banks")
    return Path(__file__).resolve().parents[1] / "data" / "actor_banks"


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def safe_name(name: str) -> str:
    s = "".join(ch for ch in str(name) if ch.isalnum() or ch in "-_")
    return s[:60] or "default"


def ratio(f1: float, f2: float) -> float:
    return max(f1, f2) / min(f1, f2) if f1 > 0 and f2 > 0 else 1.0


def speaks(p: dict) -> bool:
    """말 빠르기를 모르면(None) 말로 봄 (예전 호출과 같게)."""
    return p.get("rate") is None or p["rate"] >= RATE_MIN


class Bank:
    def __init__(self, name: str):
        self.name = safe_name(name)
        self.dir = root() / self.name
        f = self.dir / "bank.json"
        self.meta = json.loads(f.read_text()) if f.exists() else \
            {"name": self.name, "actors": {}, "next": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._arr = {}                            # (배우, 'cen'|'ecapa') → 가중 합 (save 때 씀)

    # ---------- 읽기 ----------
    def ids(self) -> list[str]:
        return list(self.meta["actors"])

    def info(self, a: str) -> dict:
        return self.meta["actors"][a]

    def _get(self, a: str, key: str) -> np.ndarray | None:
        if (a, key) not in self._arr:
            f = self.dir / a / f"{key}.npy"
            self._arr[(a, key)] = np.load(f) if f.exists() else None
        return self._arr[(a, key)]

    def cen(self, a: str) -> np.ndarray:
        return unit(self._get(a, "cen"))

    def ecapa(self, a: str) -> np.ndarray | None:
        e = self._get(a, "ecapa")
        return None if e is None else unit(e)

    def ref_path(self, a: str) -> Path:
        return self.dir / a / "ref.wav"

    def tune_path(self, a: str) -> Path:
        return self.dir / a / "tune.pt"

    def ref_len(self, a: str) -> float:
        p = self.ref_path(a)
        if not p.exists():
            return 0.0
        import soundfile as sf
        return sf.info(str(p)).duration

    # ---------- 맞추기 ----------
    def score(self, p: dict, a: str) -> float:
        if ratio(p.get("f0", 0.0), self.info(a).get("f0", 0.0)) > PITCH_RATIO:
            return -1.0
        return float(unit(p["cen"]) @ self.cen(a))

    def assign(self, people: dict) -> dict:
        """people {묶음 번호: {cen, talk, f0, rate?}}
        → {묶음 번호: (배우 | None, 'match'|'borrow'|'maybe'|'attach'|'', 닮은 정도)} — 뜻은 맨 위 설명 0~3"""
        from scipy.optimize import linear_sum_assignment
        labs = sorted(people, key=lambda s: -people[s]["talk"])
        res = {s: (None, "", 0.0) for s in labs}
        acts = self.ids()
        if not acts or not labs:
            return res
        S = np.array([[self.score(people[s], a) for a in acts] for s in labs])
        ok = [i for i, s in enumerate(labs) if speaks(people[s])]
        if ok:
            r, c = linear_sum_assignment(-S[ok])
            for i, j in zip(r, c):
                i, v = ok[i], float(S[ok[i], j])
                if v < MATCH:
                    continue
                how = "match" if v >= SURE else "borrow" if people[labs[i]]["talk"] < BORROW_MAX_S else "maybe"
                res[labs[i]] = (acts[j], how, round(v, 3))
        found = [j for j, a in enumerate(acts) if any(res[s][0] == a and res[s][1] in ("match", "borrow") for s in labs)]
        for i, s in enumerate(labs):
            if res[s][0] is None and found:
                j = max(found, key=lambda j: S[i, j])
                if S[i, j] >= ATTACH:
                    res[s] = (acts[j], "attach", round(float(S[i, j]), 3))
        return res

    # ---------- 바꾸기 (save 를 불러야 파일에 남음) ----------
    def add(self, f0: float = 0.0) -> str:
        n = self.meta["next"]
        self.meta["next"] = n + 1
        a = f"a{n}"
        shutil.rmtree(self.dir / a, ignore_errors=True)   # 저장 전에 멈춘 더빙이 남긴 같은 번호 폴더(참조·조절값)는 버림
        self.meta["actors"][a] = {"name": f"배우 {n}", "talk_s": 0.0, "f0": round(float(f0), 1), "scenes": [],
                                  "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._arr[(a, "cen")] = self._arr[(a, "ecapa")] = None
        return a

    def observe(self, a: str, scene: str, talk: float, cen=None, ecapa=None, f0: float = 0.0) -> None:
        """이 장면에서 그 배우가 말한 것을 더함: 중심·조절 목표(말한 시간 가중) · 높이(로그 평균) · 장면."""
        info = self.info(a)
        w = max(0.1, float(talk))
        for key, v in (("cen", cen), ("ecapa", ecapa)):
            if v is not None:
                old = self._get(a, key)
                self._arr[(a, key)] = (0 if old is None else old) + unit(v) * w
        if f0 > 0:
            t0, old = info.get("f0_w", 0.0), info.get("f0", 0.0)
            info["f0"] = round(float(np.exp((np.log(old) * t0 + np.log(f0) * w) / (t0 + w))) if t0 > 0 and old > 0
                               else float(f0), 1)
            info["f0_w"] = round(t0 + w, 1)
        info["talk_s"] = round(info.get("talk_s", 0.0) + float(talk), 1)
        if scene and scene not in info["scenes"]:
            info["scenes"].append(scene)

    def note(self, a: str, scene: str, how: str, sim: float = 0.0, talk: float = 0.0, who: str = "") -> None:
        """목록은 안 바꾸고 적어만 둠: 'borrow' = 이 장면에서 목소리를 빌려 씀 · 'maybe' = 닮았지만 확인이 필요한 사람."""
        if how == "borrow":
            b = self.info(a).setdefault("borrowed", [])
            if scene and scene not in b:
                b.append(scene)
        elif how == "maybe":
            m = [x for x in self.meta.setdefault("maybe", []) if not (x["scene"] == scene and x["who"] == who)]
            self.meta["maybe"] = m + [{"scene": scene, "who": who, "actor": a, "sim": round(float(sim), 3),
                                       "talk_s": round(float(talk), 1)}]

    def grow_ref(self, a: str, clips: list[np.ndarray], sr: int = SR_REF) -> bool:
        """참조가 덜 찼으면 이 장면의 말 조각(이미 다듬은 것, 긴 것부터)을 이어 붙임. 바뀌었으면 True."""
        import soundfile as sf
        have = self.ref_len(a)
        if have >= REF_FULL_S or not clips:
            return False
        p = self.ref_path(a)
        p.parent.mkdir(parents=True, exist_ok=True)
        old = sf.read(str(p), dtype="float32")[0] if p.exists() else np.zeros(0, np.float32)
        ys, acc = [old], have
        for y in clips:
            ys += [y.astype(np.float32), np.zeros(int(0.15 * sr), np.float32)]
            acc += len(y) / sr + 0.15
            if acc >= REF_MAX_S:
                break
        sf.write(str(p), np.concatenate(ys)[: int(REF_MAX_S * sr)], sr)
        self.info(a)["ref_s"] = round(self.ref_len(a), 1)
        return True

    def rename(self, a: str, name: str) -> None:
        self.info(a)["name"] = str(name)[:40]

    def merge(self, src: str, dst: str) -> None:
        """src 배우를 dst 에 합침 (같은 사람이 두 배우로 나뉘었을 때). dst 의 참조·조절값은 그대로."""
        s, d = self.info(src), self.info(dst)
        for key in ("cen", "ecapa"):
            vs, vd = self._get(src, key), self._get(dst, key)
            if vs is not None:
                self._arr[(dst, key)] = vs if vd is None else vd + vs
        d["talk_s"] = round(d.get("talk_s", 0) + s.get("talk_s", 0), 1)
        d["scenes"] += [x for x in s["scenes"] if x not in d["scenes"]]
        for x in self.meta.get("maybe", []):
            if x["actor"] == src:
                x["actor"] = dst
        self.delete(src)

    def delete(self, a: str | None = None) -> None:
        """배우 하나(a) 또는 목록 통째로(a=None) 지움 — 참조 녹음·조절값 파일까지."""
        if a is None:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.meta = {"name": self.name, "actors": {}, "next": 1}
            self._arr = {}
            return
        self.meta["actors"].pop(a, None)
        self.meta["maybe"] = [x for x in self.meta.get("maybe", []) if x["actor"] != a]
        for k in [k for k in self._arr if k[0] == a]:
            self._arr.pop(k)
        shutil.rmtree(self.dir / a, ignore_errors=True)

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        for (a, key), v in self._arr.items():
            if v is not None and a in self.meta["actors"]:
                (self.dir / a).mkdir(exist_ok=True)
                np.save(self.dir / a / f"{key}.npy", np.asarray(v, np.float32))
        self.meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = self.dir / "bank.json.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1))
        tmp.replace(self.dir / "bank.json")

    def summary(self) -> str:
        rows = [f"배우 목록 '{self.name}' ({self.dir}) · {len(self.meta['actors'])}명"]
        for a, i in self.meta["actors"].items():
            rows.append(f"  {a} {i['name']}: 말한 시간 {i.get('talk_s', 0)}초 · 높이 {i.get('f0', 0):.0f}Hz · "
                        f"참조 {i.get('ref_s', 0)}초 · 조절값 {'있음' if self.tune_path(a).exists() else '없음'} · "
                        f"장면 {len(i['scenes'])}개 ({', '.join(i['scenes'][-3:])})"
                        + (f" · 목소리 빌려 준 장면 {', '.join(i['borrowed'][-3:])}" if i.get("borrowed") else ""))
        for x in self.meta.get("maybe", []):
            name = self.info(x["actor"])["name"] if x["actor"] in self.meta["actors"] else x["actor"]
            rows.append(f"  확인 필요: 장면 {x['scene']} {x['who']} ({x['talk_s']}초) 이 {name} 와 닮음 {x['sim']} "
                        f"— 다른 사람일 수 있어 그 장면 자기 목소리로 함")
        return "\n".join(rows)


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] not in ("list", "rename", "merge", "delete"):
        print(__doc__)
        return
    cmd, B = argv[0], Bank(argv[1])
    if cmd == "rename":
        B.rename(argv[2], argv[3])
    elif cmd == "merge":
        B.merge(argv[2], argv[3])
    elif cmd == "delete":
        B.delete(argv[2] if len(argv) > 2 else None)
        if len(argv) <= 2:
            print(f"지움: {B.dir}")
            return
    if cmd != "list":
        B.save()
    print(B.summary())


if __name__ == "__main__":
    main(sys.argv[1:])
