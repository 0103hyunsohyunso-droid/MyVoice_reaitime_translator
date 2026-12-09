"""시험 공통 설정. 문장 단위(/ws)의 목소리 바꾸기(Seed-VC, 12-09)는 진짜 모델을 불러오므로 기본으로 끔.
켜서 보는 시험(test_turn_mode_uses_same_voice_converter)은 가짜 변환기로 따로 켬."""
import pytest


@pytest.fixture(autouse=True)
def _no_turn_vc(monkeypatch):
    monkeypatch.setenv("MYVOICE_TURN_VC", "0")
