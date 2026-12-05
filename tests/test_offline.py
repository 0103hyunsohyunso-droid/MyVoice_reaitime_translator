"""GPU·모델 없이 돌아가는 테스트 (운율/감정/VAD/운율보정/서버 WebSocket).
실행: python -m pytest   (프로젝트 루트에서. 설정은 pyproject.toml)"""
import io
import json
import os

import numpy as np
import soundfile as sf

os.environ["MYVOICE_WARMUP"] = "0"

from pipeline import config, emotion, tts  # noqa: E402
from pipeline import prosody as P  # noqa: E402
from pipeline.vad import Segmenter  # noqa: E402

SR = 16000


def voice(f0=120.0, dur=3.0, vib=0.03, amp=0.1, sr=SR, syl_rate=5.0):
    """모음처럼 들리는 합성 신호: 하모닉 + 억양 변화 + 음절 단위 진폭 변조."""
    t = np.arange(int(sr * dur)) / sr
    f = f0 * (1 + vib * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum((1 / k) * np.sin(k * ph) for k in range(1, 8))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * syl_rate * t) ** 2
    return (amp * y * env / 2).astype(np.float32)


def test_prosody_pitch():
    p = P.extract(voice(150), text="가" * 15)
    assert abs(p.f0_mean_hz - 150) < 8, p
    assert p.speech_rate and 4 < p.speech_rate < 6


def test_emotion_rules():
    base = P.extract(voice(120, vib=0.03, amp=0.1), text="가" * 15).to_dict()
    happy = P.extract(voice(160, vib=0.08, amp=0.2, dur=2.4), text="가" * 15)
    sad = P.extract(voice(100, vib=0.01, amp=0.05, dur=4.0), text="가" * 15)
    neu = P.extract(voice(121, vib=0.03, amp=0.1), text="가" * 15)
    assert emotion.top(emotion.from_prosody(P.delta(happy, base)))[0] == "happy"
    assert emotion.top(emotion.from_prosody(P.delta(sad, base)))[0] == "sad"
    assert emotion.top(emotion.from_prosody(P.delta(neu, base)))[0] == "neutral"


def test_fuse_and_mix():
    s = emotion.fuse({"neutral": .5, "happy": .4, "sad": .05, "angry": .05}, "happy")
    assert emotion.top(s)[0] == "happy"
    lat = {"neutral": np.zeros((1, 32, 1024)), "happy": np.ones((1, 32, 1024))}
    m = tts.mix_latents(lat, {"neutral": 0.0, "happy": 1.0, "sad": 0.0, "angry": 0.0})
    assert np.allclose(m, 1.0)
    m2 = tts.mix_latents(lat, {"neutral": 0.5, "happy": 0.5, "sad": 0, "angry": 0})
    assert np.allclose(m2, 0.5)


def test_vad_segments():
    seg = Segmenter(use_silero=False)
    noise = lambda s: (np.random.randn(int(SR * s)) * 0.001).astype(np.float32)
    sig = np.concatenate([noise(1.0), voice(130, 1.5), noise(1.0), voice(130, 1.0), noise(1.0)])
    out = []
    for i in range(0, len(sig), 1600):
        out += seg.push(sig[i:i + 1600])
    assert len(out) == 2, [len(o) / SR for o in out]
    assert 1.4 < len(out[0]) / SR < 2.6  # 발화 1.5s + 앞 0.3s + 끝 무음 0.6s


def test_apply_prosody_closed_loop():
    sr = config.TTS_SAMPLE_RATE
    wav = voice(120, 2.0, sr=sr)
    en_base = P.extract(voice(120, 2.0)).to_dict()
    out, info = tts.apply_prosody(wav, target_pitch_delta_st=2.0, en_base=en_base, energy_delta_db=4.0)
    import librosa
    got = P.extract(librosa.resample(out, orig_sr=sr, target_sr=SR)).f0_mean_st - en_base["f0_mean_st"]
    assert 1.0 < got < 2.0, (got, info)  # PITCH_TRANSFER=0.7 → 약 +1.4 반음
    assert info["gain_db"] == 2.0


def test_server_ws_with_fake_engine(tmp_path):
    config.PROFILE_DIR = tmp_path
    from fastapi.testclient import TestClient
    import app.server as S

    class Fake:
        def process(self, y, name, **kw):
            return {"text": "안녕하세요", "translation": "Hello!", "emotion": "happy", "confidence": .8,
                    "scores": {"neutral": .1, "happy": .8, "sad": .05, "angry": .05}, "acoustic_scores": {},
                    "text_emotion": "happy", "prosody": {}, "delta": {"pitch_st": 1, "pitch_var": 1.2, "energy_db": 3, "rate": 1.1},
                    "adjust": {"speed": 1.05, "pitch_shift_st": 0.5, "gain_db": 1.5}, "emotion_transfer": True,
                    "timings": {"stt_ms": 1, "prosody_ms": 1, "translate_ms": 1, "tts_ms": 1, "post_ms": 1, "total_ms": 5},
                    "wav": np.zeros(2400, np.float32)}

        def process_stream(self, y, name, **kw):
            r = self.process(y, name)
            r.pop("wav"); r.pop("timings")  # 실제 엔진처럼 meta에 timings가 없을 수도 있음
            yield "meta", r
            for _ in range(3):
                yield "audio", np.zeros(1200, np.float32)
            yield "done", {"timings": {"tts_ms": 9, "first_audio_ms": 7, "total_ms": 20}}

        def warmup(self):
            pass

    S._engine = Fake()
    c = TestClient(S.app)
    assert c.get("/").status_code == 200
    assert "neutral" in c.get("/api/script").json()
    # 등록 음성 업로드
    b = io.BytesIO(); sf.write(b, voice(120, 4.0), SR, format="WAV")
    r = c.post("/api/enroll/clip", data={"name": "테스트", "emotion": "neutral"},
               files={"file": ("a.wav", b.getvalue(), "audio/wav")})
    assert r.status_code == 200 and r.json()["seconds"] == 4.0, r.text
    # 스트리밍 모드: processing → meta → WAV 청크 3개 → done
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "profile": "테스트", "stream": True}))
        sig = np.concatenate([np.zeros(SR), voice(130, 1.5), np.random.randn(SR) * 0.001])
        pcm = (sig * 32767).astype(np.int16)
        for i in range(0, len(pcm), 1600):
            ws.send_bytes(pcm[i:i + 1600].tobytes())
        got, chunks = [], 0
        while "done" not in got:
            m = ws.receive()
            if m.get("bytes"):
                assert m["bytes"][:4] == b"RIFF"; chunks += 1
            else:
                d = json.loads(m["text"]); got.append(d["type"])
                if d["type"] in ("meta", "done"):
                    assert d["id"] == 1
        assert chunks == 3 and got.index("meta") < got.index("done")
    # 품질 우선 모드: 무음-발화-무음 PCM 전송 → 결과 JSON + WAV
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "profile": "테스트", "stream": False}))
        sig = np.concatenate([np.zeros(SR), voice(130, 1.5), np.random.randn(SR) * 0.001])
        pcm = (sig * 32767).astype(np.int16)
        for i in range(0, len(pcm), 1600):
            ws.send_bytes(pcm[i:i + 1600].tobytes())
        types = []
        while "result" not in types:
            m = json.loads(ws.receive_text()); types.append(m["type"])
        wav = ws.receive_bytes()
        assert wav[:4] == b"RIFF"
    assert "processing" in types
    assert c.get("/api/metrics").json()["summary"]["n"] == 2
    assert "Hello!" in c.get("/api/metrics.csv").text


def test_profile_dir_finds_nfd_folder(tmp_path):
    """macOS·Drive에서 온 한글 폴더(NFD)도 NFC 이름으로 찾아야 함."""
    import unicodedata
    from pipeline import profile
    config.PROFILE_DIR = tmp_path
    (tmp_path / unicodedata.normalize("NFD", "이현서")).mkdir()
    assert profile.profile_dir("이현서").exists()
    assert profile.profile_dir("없는사람").name == "없는사람"


def test_text_prep_and_rate():
    assert tts.prepare_text("Hello... I'm Lee Hyun-seo.") == "Hello, I'm Lee Hyunseo."
    assert tts.prepare_text("It's well-known…") == "It's well-known"
    # 평소 속도로 말하면 영어 자연 속도, 빠르면 더 빠르게 (단, 한국어 속도를 그대로 복사하지 않음)
    assert tts.target_en_rate(1.0) == config.EN_NATURAL_RATE
    assert tts.target_en_rate(1.3) > config.EN_NATURAL_RATE
    assert tts.target_en_rate(0.83, transfer=False) == config.EN_NATURAL_RATE
    # XTTS가 이 화자 목소리로 느리게(3.6음절/초) 말하면 speed를 올려 보정
    assert tts.speed_for(4.6, {"speech_rate": 3.6}) > 1.2
    assert P.count_syllables("I will make time", "en") == 4


def test_profile_ref_rejects_noisy_enrollment(tmp_path):
    """검사 전에 만든 시끄러운 등록 녹음(12-05 test1)으로는 변환하지 않고 다시 녹음을 부탁한다."""
    import pytest
    from app import live
    config.PROFILE_DIR = tmp_path
    sr = 16000
    t = np.arange(int(sr * 6)) / sr
    voice = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(np.float32)   # 말·쉼 반복
    rng = np.random.default_rng(0)
    clean = voice + 1e-4 * rng.standard_normal(len(t)).astype(np.float32)
    noisy = voice + 0.1 * rng.standard_normal(len(t)).astype(np.float32)
    d = tmp_path / "noisy" / "clips"
    d.mkdir(parents=True)
    sf.write(d / "neutral_0.wav", noisy, sr)
    with pytest.raises(FileNotFoundError, match="다시 녹음"):
        live._profile_ref("noisy")
    sf.write(d / "happy_0.wav", clean, sr)                 # 깨끗한 녹음이 하나라도 있으면 그것만 씀
    out = live._profile_ref("noisy")
    y, _ = sf.read(out)
    assert 4.0 < len(y) / 22050 < 7.0


def test_text_context_emotion_weighting():
    """문장이 감정을 분명히 말하면 문장을 더 믿고(최대 80%), 밋밋하면 거의 반반 (12-05)."""
    from pipeline import translate
    ac_angry = {"neutral": .05, "happy": .03, "sad": .02, "angry": .9}     # 아주 확실히 화난 목소리
    ac_bit_angry = {"neutral": .2, "happy": .1, "sad": .1, "angry": .6}   # 조금 화난 듯한 목소리
    sad_text = {"neutral": .05, "happy": 0, "sad": .9, "angry": .05}
    plain_text = {"neutral": .9, "happy": .03, "sad": .03, "angry": .04}
    assert emotion.top(emotion.fuse(ac_angry, text_scores=sad_text))[0] == "sad"          # 감정 문장이 이김
    assert emotion.top(emotion.fuse(ac_angry, text_scores=plain_text))[0] == "angry"      # 아주 확실한 목소리는 밋밋한 문장을 이김
    assert emotion.top(emotion.fuse(ac_bit_angry, text_scores=plain_text))[0] == "neutral"  # 애매한 목소리는 못 이김
    assert emotion.text_weight(sad_text) > 0.7 > 0.5 > emotion.text_weight(plain_text) > 0.4
    assert emotion.fuse(ac_angry) == ac_angry                                          # 문장 정보 없음
    # 감정 단어 대비책
    assert emotion.top(emotion.text_cues("결국 떨어졌어"))[0] == "sad"
    assert emotion.text_cues("회의는 세 시에 시작해요") is None
    # LLM 응답 읽기 + 문맥이 프롬프트에 들어감
    r = translate._parse('{"translation": "It\'s fine.", "text_scores": {"neutral": 1, "sad": 3}}', "괜찮아")
    assert r["text_emotion"] == "sad" and abs(sum(r["text_scores"].values()) - 1) < 1e-6
    assert translate._parse("not json", "x")["text_scores"] is None
    pr = translate._prompt("괜찮아", "neutral", "ko", "en", context=["강아지가 죽었어"])
    assert "강아지가 죽었어" in pr and "괜찮아" in pr


def test_enroll_loudness_restored_for_baseline(tmp_path):
    """등록 녹음은 −18 dBFS 로 키워 저장하지만 감정 기준선 음량은 원래 크기로 (12-05: 안 그러면
    새 사용자의 평소 말이 기준선보다 약 15 dB 작게 잡혀 '슬픔'으로 읽힘)."""
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import profile, voice_learn
    config.PROFILE_DIR = tmp_path
    txt = "가" * 20
    t = np.arange(int(SR * 4.0)) / SR                       # 앱 마이크처럼 작게 녹음된 평온한 목소리 (말·쉼 반복)
    quiet = (voice(150, 4.0, amp=0.02) * (np.sin(2 * np.pi * 0.5 * t) > -0.3)).astype(np.float32)
    b = io.BytesIO(); sf.write(b, quiet, SR, format="WAV")
    r = TestClient(S.app).post("/api/enroll/clip", data={"name": "크기", "emotion": "neutral"},
                               files={"file": ("a.wav", b.getvalue(), "audio/wav")})
    assert r.status_code == 200, r.text
    clip = profile.profile_dir("크기") / "clips" / "neutral_0.wav"
    assert profile.clip_gain_db(clip) > 10                  # 크게 키워 저장했고, 키운 양을 적어 둠
    base = profile.prosody_stats([clip], txt)
    live = P.extract(quiet, text=txt)                       # 실시간: 같은 크기로 평소처럼 말함
    d = P.delta(live, base)
    assert abs(d["energy_db"]) < 1.0
    assert emotion.top(emotion.from_prosody(d))[0] == "neutral"
    clip.with_suffix(".json").unlink()                      # 기록이 없으면(예전 방식) 크게 어긋남
    assert P.delta(live, profile.prosody_stats([clip], txt))["energy_db"] < -10
    # 크기를 안 바꾼 녹음(make_profile 등)은 기록 없이 그대로
    p2 = profile.save_clip("크기", "happy", quiet, SR)
    assert profile.clip_gain_db(p2) == 0.0 and not p2.with_suffix(".json").exists()


def test_translate_prompt_has_no_voice_hint():
    """Gemini 는 목소리 감정 힌트 없이 문장·문맥만 보고 감정을 먼저 판단한다 (12-05: 힌트가 문장 판단에 섞였음)."""
    from pipeline import translate
    pa = translate._prompt("회의는 세 시예요", "angry", "ko", "en", context=["또 늦었어?"])
    ps = translate._prompt("회의는 세 시예요", "sad", "ko", "en", context=["또 늦었어?"])
    assert pa == ps                                          # 목소리 감정이 바뀌어도 Gemini 가 받는 글은 똑같음
    assert "Acoustic" not in pa and "sounds:" not in pa
    assert pa.index('"text_scores"') < pa.index('"translation"')   # 감정 판단을 먼저 쓰게 함
    assert "또 늦었어?" in pa and "회의는 세 시예요" in pa
    r = translate._parse('{"text_scores": {"angry": 2, "neutral": 1}, "translation": "The meeting is at three."}', "x")
    assert r["text_emotion"] == "angry" and r["translation"].startswith("The meeting")


def test_preset_voice_listed_and_never_learned(tmp_path):
    """기본(시험용) 목소리: 목록에 표시 + '진짜 목소리' 녹음 제공. 골라도 학습하지 않고, 등록·지우기로 망가지지 않는다 (12-05)."""
    from app import live
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import profile
    config.PROFILE_DIR = tmp_path
    base = {"f0_mean_st": 30.0, "f0_std_st": 2.0, "energy_db": -30.0, "speech_rate": 4.0}
    for name in ("나", "시험용"):
        d = tmp_path / name
        d.mkdir()
        np.save(d / "speaker_embedding.npy", np.zeros(4))
        (d / "prosody.json").write_text(json.dumps({"emotions": ["neutral"], "baseline": base, "stats": {"neutral": base}}))
    d = tmp_path / "시험용"
    (d / "preset.json").write_text(json.dumps({"preset": True, "label": "시험용 목소리", "train_minutes": 24.3,
                                               "source": "Expresso (CC BY-NC 4.0)", "sample": "sample.wav"}))
    sf.write(d / "sample.wav", voice(110, 2.0), SR)
    sf.write(tmp_path / "나" / "sample.wav", voice(200, 2.0), SR)   # 사용자 폴더의 파일은 내주면 안 됨

    ps = {p["name"]: p for p in profile.list_profiles()}
    assert ps["시험용"]["preset"] and ps["시험용"]["sample"] and ps["시험용"]["train_minutes"] == 24.3
    assert not ps["나"].get("preset") and "label" not in ps["나"]
    assert profile.Profile("시험용").preset and not profile.Profile("나").preset

    c = TestClient(S.app)
    r = c.get("/api/profiles/시험용/sample")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and len(r.content) > 1000
    assert c.get("/api/profiles/나/sample").status_code == 404
    assert c.get("/api/profiles/../나/sample").status_code == 404
    b = io.BytesIO(); sf.write(b, voice(150, 4.0), SR, format="WAV")
    r = c.post("/api/enroll/clip", data={"name": "시험용", "emotion": "neutral"},
               files={"file": ("a.wav", b.getvalue(), "audio/wav")})
    assert r.status_code == 400 and not (d / "clips").exists()       # 기본 목소리에 다른 사람 녹음이 섞이지 않음
    assert c.post("/api/enroll/build", data={"name": "시험용"}).status_code == 400
    assert c.delete("/api/voice/learn", params={"profile": "시험용"}).status_code == 400
    assert (d / "preset.json").exists()

    assert live.learn_target("시험용", "1") is None                  # 골라도 내 목소리를 모으지 않음
    assert live.learn_target("나", "1") == "나"
    assert live.learn_target("나", None) is None and live.learn_target(None, "1") is None
    assert live.learn_target(live.FT_PROFILES[0], "1") is None

    # 문장 단위 통역(A 경로): 기본 목소리 주인의 음높이·크기와 비교하지 않음 → 운율 변화 0 (평소)
    from pipeline import engine as E
    orig = (E.stt.transcribe, E.emotion.classify, config.TRANSLATOR)
    E.stt.transcribe = lambda y: "안녕하세요 반가워요"
    E.emotion.classify = lambda y, d: {k: 0.25 for k in config.EMOTIONS}
    config.TRANSLATOR = "echo"
    try:
        eng, lap = E.Engine(), (lambda k: None)
        y = voice(220, 3.0, amp=0.3)                                   # 기준선(30 st, −30 dB)과 크게 다른 목소리
        d_pre = eng._front(y, eng.profile("시험용"), lap, None)["delta"]
        d_me = eng._front(y, eng.profile("나"), lap, None)["delta"]
    finally:
        E.stt.transcribe, E.emotion.classify, config.TRANSLATOR = orig
    assert d_pre["pitch_st"] == 0 and d_pre["energy_db"] == 0 and d_pre["rate"] == 1.0
    assert abs(d_me["pitch_st"]) > 3                                 # 내 목소리는 그대로 내 기준선과 비교


def test_vc_train_pick_prefers_unoptimized_judge():
    """학습 후 설정 고르기: 참조 조절은 ECAPA 를 직접 높이므로 아무도 맞추지 않은 WavLM 이 먼저 (12-05)."""
    from pipeline.vc_train import WAVLM_TIE, _pick
    a = {"name": "흉내", "score": 57.6, "score_wavlm": 92.8}
    b = {"name": "참조 조절", "score": 78.9, "score_wavlm": 92.9}
    c = {"name": "학습", "score": 60.0, "score_wavlm": 94.0}
    assert _pick([a, b])["name"] == "참조 조절"                  # WavLM 이 비슷하면 ECAPA 로
    assert _pick([a, b, c])["name"] == "학습"                     # WavLM 이 확실히 높으면 ECAPA 가 낮아도
    d = {"name": "부풀림", "score": 90.0, "score_wavlm": 92.8 - WAVLM_TIE - 0.1}
    assert _pick([a, d])["name"] == "흉내"                        # ECAPA 만 오르고 WavLM 은 떨어지면 안 고름
    assert _pick([{"name": "x", "score": 1.0}, {"name": "y", "score": 2.0}])["name"] == "y"   # WavLM 없으면 예전대로


def test_voice_waits_until_tuned(tmp_path):
    """'목소리 만들기' 뒤 목소리를 다 맞추기(약 4분) 전에는 쓰지 않는다: 상태 API·목록 표시·동시통역 연결 거절 (12-06).
    맞추기를 안 했거나 끝났거나 멈춘(오래됨) 목소리는 그냥 쓴다."""
    import time
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import voice_learn
    config.PROFILE_DIR = tmp_path
    d = tmp_path / "새사람"
    d.mkdir()
    np.save(d / "speaker_embedding.npy", np.zeros(4))
    j = voice_learn._paths("새사람")[1]
    c = TestClient(S.app)
    assert c.get("/api/voice/ready", params={"profile": "새사람"}).json()["ready"]          # 맞추기 안 함
    j.write_text(json.dumps({"enroll_tune": {"status": "queued", "started": time.time() - 60}}))
    r = c.get("/api/voice/ready", params={"profile": "새사람"}).json()
    assert not r["ready"] and 150 <= r["left_s"] <= 190
    assert {p["name"]: p for p in c.get("/api/profiles").json()}["새사람"]["tuning"]
    with c.websocket_connect("/ws/live?profile=새사람") as ws:
        m = ws.receive_json()
    assert m["type"] == "error" and m["code"] == "tuning" and "맞추는 중" in m["message"]
    j.write_text(json.dumps({"enroll_tune": {"status": "tuning", "started": time.time() - 20 * 60}}))
    assert c.get("/api/voice/ready", params={"profile": "새사람"}).json() == {"ready": True, "status": "stopped"}
    j.write_text(json.dumps({"enroll_tune": {"status": "tuned"}}))
    assert c.get("/api/voice/ready", params={"profile": "새사람"}).json()["ready"]
    assert "tuning" not in {p["name"]: p for p in c.get("/api/profiles").json()}["새사람"]
