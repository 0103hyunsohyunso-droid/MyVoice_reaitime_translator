"""배우 목록(pipeline/actor_bank) · 한 사람이 나뉜 묶음 합치기 · 이미 영어인 대사 (pipeline/dub) — GPU·모델 없이."""
import numpy as np
import pytest

from pipeline import dub

SR = 16000


def tone(f0, dur, sr=SR):
    t = np.arange(int(sr * dur)) / sr
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.02 * np.sin(2 * np.pi * 0.7 * t))) / sr
    return (0.1 * sum((1 / k) * np.sin(k * ph) for k in range(1, 6))).astype(np.float32)


def scene(f0s):
    """사람마다 0.6초 낱말 2개씩 (사이 0.4초 쉼) → (16 kHz 소리, 낱말들, 사람 번호들)."""
    words, labs, parts, t = [], [], [], 0.0
    for k, f0 in enumerate(f0s):
        for _ in range(2):
            words.append({"start": t, "end": t + 0.6, "w": " 말", "seg": len(words)})
            labs.append(k)
            parts += [tone(f0, 0.6), np.zeros(int(0.4 * SR), np.float32)]
            t += 1.0
    return np.concatenate(parts), words, labs


def vec(*xs):
    v = np.zeros(8)
    v[: len(xs)] = xs
    return dub.unit(v)


def test_already_target():
    assert dub.already_target("playing around and let the helicopter land", "en")
    assert not dub.already_target("어디가 아픈데요?", "en")
    assert not dub.already_target("OK 알겠어", "en")
    assert not dub.already_target("playing around", "zh")          # 영어 대사도 중국어로는 통역
    assert not dub.already_target("음...", "en")


def test_is_song():
    assert dub.is_song(0.04, 0.54) and dub.is_song(0.13, 0.15)                    # 재회 장면 OST 가사
    assert not dub.is_song(0.34, 0.33) and not dub.is_song(0.68, 0.10)            # 음악 위 대사
    assert not dub.is_song(0.03, 0.01)                                            # 웃음 (말도 노래도 아님)


def test_song_flags_need_company():
    # 12-08 재회 장면 OST 가사 6줄 (몇 초 간격) + 그 사이 대사 하나
    E = [((132.5, 135.0), (0.04, 0.54)), ((141.2, 143.0), (0.13, 0.15)), ((145.6, 147.5), (0.19, 0.30)),
         ((149.3, 152.0), (0.03, 0.47)), ((155.8, 158.0), (0.05, 0.33)), ((159.8, 160.5), (0.03, 0.18)),
         ((176.8, 178.0), (0.68, 0.10))]
    assert dub.song_flags([e[0] for e in E], [e[1] for e in E]) == [True] * 6 + [False]
    # 술집 장면: 음악이 깔린 짧은 대사 두 개가 30초 떨어져 하나씩 → 노래 아님
    C = [((122.1, 122.6), (0.29, 0.34)), ((125.3, 127.0), (0.55, 0.27)), ((154.2, 155.0), (0.18, 0.31))]
    assert dub.song_flags([c[0] for c in C], [c[1] for c in C]) == [False, False, False]
    assert dub.song_flags([(10.0, 14.0)], [(0.1, 0.5)]) == [True]                  # 혼자여도 길고 확실하면 노래


def test_relabel_orders_by_talk():
    words = [{"start": i, "end": i + d} for i, d in enumerate([0.5, 0.5, 2.0, 0.3, 0.3])]
    new, o2n = dub.relabel(words, [5, 5, 7, 9, 9], {9: 5})
    assert new == [1, 1, 0, 1, 1] and o2n == {5: 1, 7: 0, 9: 1}


def test_merge_similar_joins_split_person_but_not_other_gender():
    y16, words, labs = scene([220, 230, 110])
    cents = {0: vec(1, 0.3), 1: vec(1, 0.6), 2: vec(0.9, 0.5, 0.3)}      # 셋 다 닮았지만 2 는 높이가 절반
    new, cn, done = dub.merge_similar(y16, words, labs, cents, th=0.55)
    assert len(done) == 1 and sorted(done[0][0] + done[0][1]) == [0, 1]
    assert len(set(new)) == 2 and new[0] == new[2] != new[4]
    assert set(cn) == set(new)
    same, *_ = dub.merge_similar(y16, words, labs, cents, th=1.0)       # 1 = 끔
    assert same == labs


@pytest.fixture
def bank(tmp_path, monkeypatch):
    monkeypatch.setenv("MYVOICE_ACTOR_DIR", str(tmp_path))
    from pipeline import actor_bank as AB
    return AB


def test_bank_assign_match_attach_new(bank):
    B = bank.Bank("드라마 시험!")
    assert B.name == "드라마시험"                                     # 파일 이름에 못 쓰는 글자는 뺌
    a1, a2 = B.add(240.0), B.add(110.0)
    B.observe(a1, "A", 40, cen=vec(1, 0, 0), f0=240.0)
    B.observe(a2, "A", 30, cen=vec(0, 1, 0), f0=110.0)
    got = B.assign({0: {"cen": vec(0.95, 0.1), "talk": 20, "f0": 250.0},     # a1 과 같음
                    1: {"cen": vec(0.1, 0.9), "talk": 15, "f0": 105.0},      # a2 와 같음
                    2: {"cen": vec(0.7, 0, 0.7), "talk": 5, "f0": 260.0},    # a1 조각 (0.5~0.6)
                    3: {"cen": vec(0.1, 0.95), "talk": 8, "f0": 240.0},      # a2 와 닮았지만 높이 2배 넘게 다름
                    4: {"cen": vec(0, 0, 0, 1), "talk": 9, "f0": 200.0}})    # 새 사람
    assert got[0][:2] == (a1, "match") and got[1][:2] == (a2, "match")
    assert got[2][:2] == (a1, "attach")
    assert got[3][0] is None and got[4][0] is None


def test_bank_ref_grows_then_freezes_and_survives_reload(bank):
    B = bank.Bank("x")
    a = B.add(200.0)
    B.observe(a, "A", 12, cen=vec(1), ecapa=vec(0, 1), f0=200.0)
    clip = np.full(int(bank.SR_REF * 4.0), 0.1, np.float32)
    assert B.grow_ref(a, [clip, clip, clip])                          # 12초 + 쉼
    assert 12 < B.ref_len(a) < 13
    assert B.grow_ref(a, [clip] * 5)                                  # 25초까지만
    assert abs(B.ref_len(a) - bank.REF_MAX_S) < 0.01
    assert not B.grow_ref(a, [clip])                                  # 다 찼으면 그대로 (조절값을 다시 씀)
    B.observe(a, "B", 8, cen=vec(1, 1), f0=220.0)
    B.save()
    R = bank.Bank("x")
    assert R.info(a)["scenes"] == ["A", "B"] and R.info(a)["talk_s"] == 20.0
    assert 200 < R.info(a)["f0"] < 220
    assert np.allclose(R.cen(a), dub.unit(vec(1) * 12 + vec(1, 1) * 8), atol=1e-5)
    assert np.allclose(R.ecapa(a), vec(0, 1), atol=1e-6)


def test_bank_unsaved_actor_folder_is_not_reused(bank):
    B = bank.Bank("z")
    a = B.add()
    B.grow_ref(a, [np.full(bank.SR_REF * 5, 0.1, np.float32)])        # 참조는 썼지만 save 전에 멈춤
    R = bank.Bank("z")
    assert R.ids() == [] and R.add() == a and R.ref_len(a) == 0.0       # 같은 번호를 새로 받으면 남은 참조는 버림


def test_bank_merge_rename_delete(bank):
    B = bank.Bank("y")
    a1, a2 = B.add(), B.add()
    B.observe(a1, "A", 10, cen=vec(1))
    B.observe(a2, "B", 5, cen=vec(0, 1))
    B.rename(a1, "주인공")
    B.merge(a2, a1)
    B.save()
    R = bank.Bank("y")
    assert R.ids() == [a1] and R.info(a1)["name"] == "주인공" and R.info(a1)["scenes"] == ["A", "B"]
    assert not (R.dir / a2).exists()
    R.delete()
    assert not R.dir.exists()


def test_speech_rate():
    assert dub.speech_rate("안녕하세요 반가워요", 2.0) == 4.5                    # 한글 9자 / 2초
    assert dub.speech_rate("흐흐 어", 2.0) == 1.5                                # 웃음 → 느림
    assert 3.5 < dub.speech_rate("playing around and let the helicopter land", 3.0) < 6.5


def test_bank_slow_cluster_is_not_matched(bank):
    """말 빠르기가 느린 묶음(웃음·숨·노래)은 아무리 닮아도 배우와 짝짓지 않음 — 이 장면에서 찾은 배우에 붙기만."""
    B = bank.Bank("r")
    a1 = B.add(240.0)
    B.observe(a1, "A", 40, cen=vec(1), f0=240.0)
    got = B.assign({0: {"cen": vec(1, 0.1), "talk": 9, "f0": 240.0, "rate": 1.8}})
    assert got[0][0] is None
    got = B.assign({0: {"cen": vec(1, 0.05), "talk": 30, "f0": 240.0, "rate": 5.0},
                    1: {"cen": vec(1, 0.1), "talk": 9, "f0": 240.0, "rate": 1.8}})
    assert got[0][:2] == (a1, "match") and got[1][:2] == (a1, "attach")


def test_bank_unsure_match_borrows_or_waits(bank):
    """닮은 정도가 MATCH~SURE 사이: 짧게 말한 묶음은 목소리만 빌리고, 길게 말한 묶음은 자기 목소리(후보) — 목록은 둘 다 그대로."""
    B = bank.Bank("m")
    a1 = B.add(240.0)
    B.observe(a1, "A", 40, cen=vec(1), f0=240.0)
    mid = vec(1, 0.9)                                                  # 닮은 정도 ≈ 0.74 (닮은 두 여배우와 비슷)
    assert bank.MATCH <= float(mid @ vec(1)) < bank.SURE
    assert B.assign({0: {"cen": mid, "talk": 8, "f0": 250.0, "rate": 5.0}})[0][:2] == (a1, "borrow")
    got = B.assign({0: {"cen": mid, "talk": 40, "f0": 250.0, "rate": 5.0},
                    1: {"cen": vec(1, 0.8, 0, 1), "talk": 9, "f0": 250.0, "rate": 5.0}})   # 조각 0.55
    assert got[0][:2] == (a1, "maybe")
    assert got[1][0] is None                                            # 후보 배우에는 붙이지 않음
    B.note(a1, "C", "maybe", 0.74, 40, who="사람 0")
    B.note(a1, "C", "maybe", 0.74, 40, who="사람 0")                   # 같은 장면·사람은 한 번만
    B.note(a1, "E", "borrow")
    B.save()
    R = bank.Bank("m")
    assert len(R.meta["maybe"]) == 1 and R.info(a1)["borrowed"] == ["E"] and R.info(a1)["scenes"] == ["A"]
    assert "확인 필요" in R.summary()
    a2 = R.add()
    R.merge(a1, a2)
    assert R.meta["maybe"][0]["actor"] == a2


def test_bank_assign_learns_only_from_sure_speech(bank, monkeypatch):
    """dub.bank_assign: 확실한 사람만 목록을 바꾸고(learn), 빌린 사람·느린 묶음은 안 바꿈 · 느린 묶음은 새 배우도 안 됨."""
    monkeypatch.setattr(bank, "NEW_MIN_S", 1.0)
    words, labs, parts, t = [], [], [], 0.0
    for k, (f0, txt) in enumerate([(220, " 말이에요"), (110, " 말이에요"), (300, " 흐")]):
        for _ in range(2):
            words.append({"start": t, "end": t + 0.6, "w": txt, "seg": len(words)})
            labs.append(k)
            parts += [tone(f0, 0.6), np.zeros(int(0.4 * SR), np.float32)]
            t += 1.0
    y16 = np.concatenate(parts)
    B = bank.Bank("d")
    a1, a2 = B.add(220.0), B.add(110.0)
    B.observe(a1, "A", 40, cen=vec(1), f0=220.0)
    B.observe(a2, "A", 40, cen=vec(0, 1), f0=110.0)
    cents = {0: vec(1, 0.05), 1: vec(0.9, 1), 2: vec(0, 0, 1)}     # 0 확실 · 1 은 a2 와 0.78 밑 · 2 는 새 목소리지만 느림
    new, out = dub.bank_assign(B, y16, words, labs, cents, log=lambda m: None, scene="B")
    by = {o["actor"]: o for o in out.values()}
    assert by[a1]["how"] == "match" and by[a1]["learn"] and by[a1]["spans"]
    assert by[a2]["how"] == "borrow" and not by[a2]["learn"]
    assert len(out) == 2 and B.ids() == [a1, a2]                        # 느린 묶음 2 는 새 배우가 안 됨
    assert B.info(a2)["borrowed"] == ["B"]
