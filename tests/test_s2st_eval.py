"""v2 비교 채점기(pipeline/s2st_eval.py) 오프라인 테스트 — GPU·모델 없이 돈다."""
import numpy as np

from pipeline import s2st_eval as S


def test_t_block_has_10_korean_then_10_english():
    t = S.t_block()
    assert len(t) == 20
    assert [r["lang"] for r in t] == ["ko"] * 10 + ["en"] * 10
    assert t[0]["id"] == "T1_000" and t[19]["id"] == "T1_019"


def test_ko_items_pair_with_matching_english():
    items = S.ko_items()
    assert len(items) == 10
    by_id = {r["id"]: r for r in items}
    assert "milk" in by_id["T1_000"]["ref_en"]
    assert "charger" in by_id["T1_004"]["ref_en"]
    assert by_id["T1_002"]["ref_en"] is None          # 화요일 약속: 짝 없음
    assert "hard work" in by_id["T1_009"]["ref_en"]


def test_normalize_matches_poster_scale():
    anchor = (0.3171, 0.7351)                          # eval_sim3 ECAPA 영어: 가장 비슷한 남 / 실제 나
    assert S.normalize(0.3171, anchor) == 0.0
    assert round(S.normalize(0.7351, anchor), 6) == 100.0
    assert S.normalize(0.2, anchor) < 0                # 가장 비슷한 남보다도 덜 비슷하면 음수


def test_anchors_load_from_poster_results():
    a = S.load_anchors()
    lo, hi = a["ecapa"]["en"]
    assert 0.3 < lo < 0.33 and 0.73 < hi < 0.74


def test_speech_bounds_finds_voiced_part():
    sr = 16000
    y = np.zeros(sr * 3, np.float32)
    y[sr: 2 * sr] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    s0, s1 = S.speech_bounds(y, sr)
    assert abs(s0 - 1.0) < 0.1 and abs(s1 - 2.0) < 0.1
