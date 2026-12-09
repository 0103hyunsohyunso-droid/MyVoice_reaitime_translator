"""GPU·모델 없이 돌아가는 테스트 (운율/감정/VAD/운율보정/서버 WebSocket).
실행: python -m pytest   (프로젝트 루트에서. 설정은 pyproject.toml)"""
import io
import json
import os
from pathlib import Path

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


def test_turn_mode_uses_same_voice_converter(tmp_path, monkeypatch):
    """12-09: 문장 단위(/ws)도 XTTS 영어를 동시통역과 같은 목소리 변환기(Seed-VC)에 넣음.
    스트리밍은 조각마다 바로 + 끝에 꼬리, 품질 우선은 통째로. 내보내는 WAV 는 변환기 샘플레이트(22050)."""
    config.PROFILE_DIR = tmp_path
    from fastapi.testclient import TestClient
    import app.server as S
    from app import live
    monkeypatch.setenv("MYVOICE_TURN_VC", "1")
    made, log = [], []

    class FakeVC:
        sr = 22050
        def reset(self): log.append("reset")
        def push(self, x, sr_in):
            assert sr_in == config.TTS_SAMPLE_RATE
            log.append("push")
            return np.full(len(x) * 22050 // sr_in, 0.1, np.float32)
        def flush(self):
            log.append("flush")
            return np.full(500, 0.1, np.float32)

    def fake_new_vc(profile):
        made.append(profile)
        return FakeVC(), "전용 학습 + 참조 조절"
    monkeypatch.setattr(live, "new_vc", fake_new_vc)
    monkeypatch.setattr(live, "voice_ready", lambda p, start=False: {"ready": True, "status": "fixed"})

    class Fake:
        def process(self, y, name, **kw):
            return {"text": "안녕", "translation": "Hi", "emotion": "neutral", "confidence": 1.0, "scores": {},
                    "acoustic_scores": {}, "text_emotion": "neutral", "prosody": {}, "delta": {}, "adjust": {},
                    "emotion_transfer": True, "timings": {"total_ms": 1}, "wav": np.zeros(2400, np.float32)}

        def process_stream(self, y, name, **kw):
            r = self.process(y, name); r.pop("wav"); r.pop("timings")
            yield "meta", r
            for _ in range(3):
                yield "audio", np.zeros(2400, np.float32)
            yield "done", {"timings": {"total_ms": 20}}

        def warmup(self):
            pass

    S._engine = Fake()
    from pipeline import metrics
    monkeypatch.setattr(S, "tracker", metrics.Tracker())              # 다른 시험의 지표 수에 섞이지 않게
    c = TestClient(S.app)
    sig = np.concatenate([np.zeros(SR), voice(130, 1.5), np.random.randn(SR) * 0.001])
    pcm = (sig * 32767).astype(np.int16)

    def run(stream):
        got, wavs = {}, []
        with c.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "config", "profile": "이현서", "stream": stream}))
            for i in range(0, len(pcm), 1600):
                ws.send_bytes(pcm[i:i + 1600].tobytes())
            while "done" not in got and not (wavs and "result" in got):
                m = ws.receive()
                if m.get("bytes"):
                    w, sr = sf.read(io.BytesIO(m["bytes"]))
                    wavs.append((len(w), sr))
                else:
                    d = json.loads(m["text"]); got[d["type"]] = d
        return got, wavs

    got, wavs = run(True)
    assert [sr for _, sr in wavs] == [22050] * 4                     # 조각 3개 + 꼬리 1개, 모두 변환기 소리
    assert wavs[-1][0] == 500 and got["meta"]["vc"] == "전용 학습 + 참조 조절"
    assert "vc_first_ms" in got["done"]["timings"] and log[0] == "reset" and log[-1] == "flush"
    got, wavs = run(False)
    assert wavs == [(2400 * 22050 // config.TTS_SAMPLE_RATE + 500, 22050)]
    assert got["result"]["vc"] == "전용 학습 + 참조 조절" and "vc_ms" in got["result"]["timings"]
    assert made == ["이현서", "이현서"]                               # 연결마다 한 번만 준비

    monkeypatch.setenv("MYVOICE_TURN_VC", "0")                        # 끄면 예전처럼 XTTS 소리 그대로
    got, wavs = run(False)
    assert wavs == [(2400, config.TTS_SAMPLE_RATE)] and "vc" not in got["result"]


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
    # 등록 음성 업로드 — 말·쉼이 번갈아 있어야 함 (12-05부터 쉼 없이 꽉 찬 소리는 '주변 소리가 커요'로 거절됨)
    t = np.arange(int(SR * 4.0)) / SR
    clip = (voice(120, 4.0) * (np.sin(2 * np.pi * 0.5 * t) > -0.3)).astype(np.float32)
    b = io.BytesIO(); sf.write(b, clip, SR, format="WAV")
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


def test_voice_waits_until_tuned(tmp_path, monkeypatch):
    """사용자 목소리는 맞추기(참조 조절)가 끝나야 쓴다: 상태 API·목록 표시·동시통역 연결 거절 (12-06).
    12-06 사용자: "앱에서는 무조건 맞추고 나서 그 목소리를 사용" → 안 했거나 실패·멈춘 목소리도 맞추기 전 상태로 쓰지 않고
    고르는 순간 다시 맞춘다 (3번까지, 그 뒤엔 '다시 녹음'). 못 맞추는 서버(GPU 없음)만 예전처럼 그냥 씀."""
    import time
    from pathlib import Path
    from app import live
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import voice_learn
    config.PROFILE_DIR = tmp_path
    d = tmp_path / "새사람"
    d.mkdir()
    np.save(d / "speaker_embedding.npy", np.zeros(4))
    j = voice_learn._paths("새사람")[1]
    c = TestClient(S.app)
    ready = lambda: c.get("/api/voice/ready", params={"profile": "새사람"}).json()
    row = lambda: {p["name"]: p for p in c.get("/api/profiles").json()}["새사람"]
    tries = lambda: json.loads(j.read_text())["enroll_tune"]["tries"]

    monkeypatch.setattr(voice_learn, "can_tune", lambda: False)        # GPU 없는 서버: 맞추기 없이 그냥 씀 (예전대로)
    assert ready() == {"ready": True, "status": "none"}

    spawned = []
    monkeypatch.setattr(voice_learn, "can_tune", lambda: True)
    monkeypatch.setattr(voice_learn, "_quick_runner", None)           # 여기선 예전 길(학습 프로세스) — 빠른 길은 아래 시험
    monkeypatch.setattr(voice_learn, "_spawn", lambda name, *a: spawned.append((name, a)) or Path("x.log"))
    assert row()["untuned"] and not spawned                            # 목록만 볼 땐 시작 안 함
    r = ready()                                                        # 고르면 맞추기 시작
    assert not r["ready"] and r["status"] == "queued" and voice_learn.TUNE_EXPECT_S - 40 <= r["left_s"] <= voice_learn.TUNE_EXPECT_S
    assert spawned == [("새사람", ("--mode", "enroll"))] and tries() == 1
    assert row()["tuning"]
    with c.websocket_connect("/ws/live?profile=새사람") as ws:
        m = ws.receive_json()
    assert m["type"] == "error" and m["code"] == "tuning" and "맞추는 중" in m["message"]
    assert len(spawned) == 1                                           # 맞추는 중엔 또 시작하지 않음

    j.write_text(json.dumps({"enroll_tune": {"status": "tuning", "started": time.time() - 20 * 60, "tries": 1}}))
    r = ready()                                                        # 멈춤(오래됨) → 다시 맞춤
    assert not r["ready"] and r["status"] == "queued" and len(spawned) == 2 and tries() == 2
    j.write_text(json.dumps({"enroll_tune": {"status": "failed", "error": "x", "tries": 2}}))
    assert not ready()["ready"] and len(spawned) == 3 and tries() == 3  # 실패 → 다시 맞춤 (3번째)
    j.write_text(json.dumps({"enroll_tune": {"status": "failed", "error": "x", "tries": 3}}))
    r = ready()                                                        # 3번 실패 → 그만, 다시 녹음
    assert r["ready"] is False and r["status"] == "failed" and "다시 녹음" in r["message"] and len(spawned) == 3
    assert row()["tune_failed"]
    with c.websocket_connect("/ws/live?profile=새사람") as ws:
        m = ws.receive_json()
    assert m["code"] == "tuning" and m["status"] == "failed" and "다시 녹음" in m["message"]

    for st in ("tuned", "kept"):                                       # 맞추기 끝 (kept: 맞추기 전이 더 닮아서 그대로)
        j.write_text(json.dumps({"enroll_tune": {"status": st}}))
        assert ready() == {"ready": True, "status": st}
        assert not {"tuning", "untuned", "tune_failed"} & set(row())
    j.write_text(json.dumps({"enroll_tune": {"status": "failed", "tries": 3}}))
    (d / "voice.json").write_text("{}")                                # 모은 목소리로 학습해 고른 설정이 있으면 씀
    assert ready() == {"ready": True, "status": "learned"}
    (d / "voice.json").unlink()

    # 맞췄다는데 맞춘 값을 못 불러오면 (그 뒤 녹음이 바뀜 등) 맞추기 전 목소리로 몰래 쓰지 않고 다시 맞춤
    j.write_text(json.dumps({"enroll_tune": {"status": "tuned"}}))
    monkeypatch.setattr(live, "new_vc", lambda profile: (object(), "학습 없이 흉내"))
    with c.websocket_connect("/ws/live?profile=새사람") as ws:
        m = ws.receive_json()
    assert m["code"] == "tuning" and len(spawned) == 4 and tries() == 1
    assert live.voice_ready("이현서", start=True) == {"ready": True, "status": "fixed"} and len(spawned) == 4


def test_quick_tune_in_server(tmp_path, monkeypatch):
    """빠른 맞추기 (12-07, 교수님 데모): 서버 안 스레드에서 바로 맞춤 → 남은 시간 약 1분 표시 → 끝나면 바로 씀.
    서버를 다시 켜서 스레드가 사라지면 기다리지 않고 다시 맞춤. live.quick_tune 은 맞춘 값 저장·상태 기록 (모델은 가짜)."""
    import threading
    import time
    from pathlib import Path
    import soundfile as sf
    from app import live
    from app import server as S  # noqa: F401  (서버를 불러오면 빠른 길이 등록됨)
    from pipeline import voice_learn
    assert voice_learn._quick_runner is live.quick_tune
    config.PROFILE_DIR = tmp_path
    d = tmp_path / "새사람"
    (d / "clips").mkdir(parents=True)
    monkeypatch.setattr(voice_learn, "can_tune", lambda: True)
    j = voice_learn._paths("새사람")[1]
    et = lambda: json.loads(j.read_text())["enroll_tune"]

    go, calls = threading.Event(), []

    def runner(name, tries):
        calls.append((name, tries))
        go.wait(5)
        with voice_learn._lock:
            st = voice_learn._read(name)
            st["enroll_tune"] = {"status": "tuned", "tries": tries, "mode": "quick"}
            voice_learn._write(name, st)

    monkeypatch.setattr(voice_learn, "_quick_runner", runner)
    r = live.voice_ready("새사람", start=True)
    assert not r["ready"] and r["status"] == "queued" and r["expected_s"] == 60 and calls == [("새사람", 1)]
    assert et()["mode"] == "quick"
    assert not live.voice_ready("새사람", start=True)["ready"] and len(calls) == 1   # 맞추는 중엔 또 시작 안 함
    go.set()
    voice_learn._train_procs["새사람"].th.join(5)
    assert live.voice_ready("새사람") == {"ready": True, "status": "tuned"}

    voice_learn._train_procs.pop("새사람")                              # 서버를 다시 켬: 스레드 없음 → 바로 다시 맞춤
    j.write_text(json.dumps({"enroll_tune": {"status": "tuning", "mode": "quick", "started": time.time() - 5, "tries": 1}}))
    r = live.voice_ready("새사람", start=True)
    assert r["status"] == "queued" and calls[-1] == ("새사람", 2)
    voice_learn._train_procs["새사람"].th.join(5)

    # live.quick_tune: 목표 지문 → 맞추기 → 저장 (모델은 가짜). 연습 문장이 안 닮아지면 저장하지 않고 kept
    sr = 16000
    t = np.arange(4 * sr) / sr
    sf.write(d / "clips" / "neutral_0.wav", (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr)
    monkeypatch.setattr(voice_learn, "enroll_problem", lambda y, sr: None)
    import pipeline.speaker_verify as SV
    import pipeline.vc_stream as VS
    from pipeline import ref_tune
    monkeypatch.setattr(SV, "emb_ecapa", lambda y: np.ones(4, np.float32))
    monkeypatch.setattr(live, "_profile_ref", lambda name: str(d / "clips" / "neutral_0.wav"))
    monkeypatch.setattr(live, "_seedvc_base", lambda: ("ck", "cfg"))
    monkeypatch.setattr(live, "_get_models", lambda ck, cfg: None)

    class FakeVC:
        def __init__(self, *a, **k):
            self.model = self.semantic_fn = self.vocoder = self.campplus = self.to_mel = self.mel_args = None

    monkeypatch.setattr(VS, "StreamVC", FakeVC)
    seen = {}
    for after, want in ((70.0, "tuned"), (40.0, "kept")):
        monkeypatch.setattr(ref_tune, "tune", lambda vc, tgt, log=None, lock=None, a=after:
                            seen.update(lock=lock, tgt=tgt) or {"before": 50.0, "after": a, "took_s": 1.0})
        monkeypatch.setattr(ref_tune, "save", lambda vc, path, ref, info: Path(path).write_bytes(b"x"))
        live.quick_tune("새사람", tries=1)
        assert et()["status"] == want and et()["mode"] == "quick"
        assert (d / "tune_enroll.pt").exists() == (want == "tuned")
    assert seen["lock"] is live._gpu_lock and abs(np.linalg.norm(seen["tgt"]) - 1) < 1e-5
    live._models.pop("ck", None)


def test_learn_other_voice_and_turn_mode(tmp_path):
    """쓸수록 닮아 가기 (12-06): 계정 주인이 다른 사람 목소리(엄마)를 골라도 모으되 주인이 한 말은 버리고,
    문장 단위 통역(/ws)에서도 모은다."""
    import time as _t
    from fastapi.testclient import TestClient
    import app.server as S
    from pipeline import voice_learn as VL
    config.PROFILE_DIR = tmp_path
    for n in ("엄마", "나", "시험용"):
        (tmp_path / n / "clips").mkdir(parents=True)
    (tmp_path / "시험용" / "preset.json").write_text(json.dumps({"preset": True}))

    # 1) 문장 단위 말 한 마디 → 모을 조각: 1초 미만 버림 · 15초 넘으면 15초씩 · 시끄러우면 버림
    quiet = np.zeros(int(0.5 * SR), np.float32)
    fl = VL.Floor()
    fl.feed(np.random.default_rng(1).standard_normal(2 * SR).astype(np.float32) * 1e-4)   # 조용한 방 (−80 dB)
    assert VL.turn_pieces(np.concatenate([quiet, voice(200, 0.4)]), fl.value()) == []
    ps = VL.turn_pieces(np.concatenate([quiet, voice(200, 19.0), quiet]), fl.value())
    assert [round(len(p) / SR) for p in ps] == [15, 5]
    hiss = np.random.default_rng(0).standard_normal(3 * SR).astype(np.float32) * 0.05     # 시끄러운 곳
    fl2 = VL.Floor()
    fl2.feed(hiss)
    assert VL.turn_pieces(voice(200, 3.0) + hiss, fl2.value()) == []

    # 2) 계정 주인 비교: 고른 목소리(엄마) 화자 확인을 통과해도 주인(나) 지문에 더 가까우면 버림
    e = np.array([1.0, 0.0, 0.0], np.float32)
    prints = {"엄마": np.array([0.6, 0.8, 0.0], np.float32)}
    orig = (VL._speaker_ok, VL._enroll_print)
    VL._speaker_ok = lambda name, y: (True, 0.6, e)
    try:
        y = voice(200, 2.0)
        prints["나"] = np.array([0.7, 0.0, 0.714], np.float32)        # 주인 쪽 0.7 > 0.6 − 0.05 → 버림
        VL._enroll_print = lambda n: prints.get(n)
        VL.accept("엄마", y, owner="나")
        assert VL.status("엄마")["seconds"] == 0
        prints["나"] = np.array([0.3, 0.0, 0.954], np.float32)        # 주인 쪽 0.3 → 엄마가 한 말로 받음
        VL.accept("엄마", y, owner="나")
        assert VL.status("엄마")["seconds"] == 2.0
        VL.accept("나", y, owner="나")                                 # 내 목소리를 골랐을 때는 비교 안 함
        assert VL.status("나")["seconds"] == 2.0
    finally:
        VL._speaker_ok, VL._enroll_print = orig

    # 3) 문장 단위 WebSocket: learn 을 켜면 고른 목소리 + 계정 주인 이름으로 넘김. 끄거나 기본 목소리면 안 넘김
    class Fake:
        def process(self, y, name, **kw):
            return {"text": "안녕", "translation": "Hi", "emotion": "neutral", "confidence": 1.0, "scores": {},
                    "acoustic_scores": {}, "text_emotion": "neutral", "prosody": {}, "delta": {}, "adjust": {},
                    "emotion_transfer": True, "timings": {"total_ms": 1}, "wav": np.zeros(2400, np.float32)}

        def warmup(self):
            pass

    S._engine = Fake()
    calls = []
    orig_accept = VL.accept
    VL.accept = lambda name, y, owner=None: calls.append((name, owner, round(len(y) / SR, 1)))
    try:
        c = TestClient(S.app)
        sig = np.concatenate([np.zeros(SR), voice(200, 2.0), np.zeros(SR)])
        pcm = (sig * 32767).astype(np.int16)
        for prof_name, learn, want in (("엄마", True, [("엄마", "나")]), ("엄마", False, []), ("시험용", True, [])):
            calls.clear()
            with c.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "config", "profile": prof_name, "stream": False,
                                         "learn": learn, "owner": "나"}))
                for i in range(0, len(pcm), 1600):
                    ws.send_bytes(pcm[i:i + 1600].tobytes())
                while json.loads(ws.receive_text())["type"] != "result":
                    pass
                ws.receive_bytes()
            for _ in range(20):
                if len(calls) >= len(want):
                    break
                _t.sleep(0.05)
            assert [(n, o) for n, o, _s in calls] == want, (prof_name, learn, calls)
            assert all(s >= 1.0 for _n, _o, s in calls)
    finally:
        VL.accept = orig_accept


def test_app_check_page(tmp_path):
    """scripts/app_check_page.py: 앱 목소리 점검 결과 → 정적 페이지 (test2 < test10 순서, 점수·소리 경로, 데모 비교표)."""
    import importlib.util
    import json
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("app_check_page", Path(__file__).parents[1] / "scripts" / "app_check_page.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    r = lambda b, a, hz: {"before": {"wavlm": b, "ecapa": 30.0}, "after": {"wavlm": a, "ecapa": 70.0},  # noqa: E731
                          "kind": "등록 녹음으로 참조 조절", "enroll_s": 55, "ref_s": 17.0, "pitch_hz": hz}
    root = tmp_path / "app_check"
    root.mkdir()
    (root / "results.json").write_text(json.dumps({"test10": r(80.0, 91.0, 120), "test2": r(91.7, 96.3, 210),
                                                   "<b>": r(70.0, 80.0, 150)}), encoding="utf-8")
    (tmp_path / "demo_check").mkdir()
    (tmp_path / "demo_check" / "results.json").write_text(json.dumps({"zeroth_112": r(76.7, 91.9, 108)}), encoding="utf-8")
    html = m.build(root).read_text(encoding="utf-8")
    assert html.index("test2/real.wav") < html.index("test10/real.wav")       # 숫자 순서
    assert "96.3" in html and "꽤 닮음" in html and "덜 닮음" in html
    assert "<b>/real.wav" not in html and "&lt;b&gt;" in html                 # 이름은 이스케이프
    assert "zeroth_112" in html and "앱에서 만든 목소리 점검 (3명)" in html
    assert m.natural("test10") > m.natural("test9")


def test_speech_rate_stretch_and_matcher():
    """말 빠르기: 실시간 늘이기·줄이기는 길이만 바꾸고 높이는 그대로, 배율은 1.08배/0.92배 안에서만."""
    from pipeline import speech_rate as SR
    sr = 24000
    x = voice(f0=180, dur=3.0, sr=sr)
    for rate in (0.92, 1.0, 1.08):
        st = SR.Stretcher(sr)
        y = np.concatenate([st.push(x[i:i + 960], rate) for i in range(0, len(x), 960)] + [st.flush()])
        assert abs(len(y) / len(x) - 1 / rate) < 0.02
        assert np.abs(y).max() < 1.2 * np.abs(x).max()           # 겹친 곳에서 커지지 않음
        import librosa
        f_in, f_out = (np.median(librosa.yin(z, fmin=80, fmax=400, sr=sr)) for z in (x, y))
        assert abs(f_out / f_in - 1) < 0.02                       # 목소리 높이는 그대로
    st = SR.Stretcher(sr)                                          # 배율 1 이면 소리 그대로
    y = np.concatenate([st.push(x, 1.0), st.flush()])
    assert np.abs(y[400: len(x) - 400] - x[400:-400]).max() < 1e-4   # (맨 앞 15 ms 만 살짝 커짐)
    # 목표: 기준과 같은 한국어 빠르기면 영어 기준 그대로, 1.25배 빠른 사람이면 영어도 1.25배
    assert SR.target_en_rate(SR.KO_NORM) == SR.EN_NORM
    assert abs(SR.target_en_rate(SR.KO_NORM * 1.25) - SR.EN_NORM * 1.25) < 1e-9
    # Gemini 가 기준(3.93)보다 느리게 말하는데 그 사람은 빠름 → 빠르게, 단 최대 1.08배
    rm = SR.RateMatcher(target=5.0)
    for _ in range(10):                                            # 1초 말하고 3음절씩 → 3 음절/초
        rm.add_audio(voice(dur=1.0, sr=sr), sr)
        rm.add_text(" hello there")                                  # Gemini 자막 조각은 앞에 띄어쓰기를 달고 옴
        rm.add_audio(np.zeros(sr // 2, np.float32), sr)            # 0.5초 쉼은 말한 시간에서 빠짐
    assert 2.9 < rm.gemini_rate() < 3.3
    f = [rm.factor() for _ in range(30)][-1]
    assert abs(f - SR.RATE_MAX) < 1e-3
    rm = SR.RateMatcher(target=2.0)                                # 아주 느린 사람 → 최소 0.92배
    assert abs([rm.factor() for _ in range(30)][-1] - SR.RATE_MIN) < 1e-3


def test_speech_rate_profile_and_switch(tmp_path, monkeypatch):
    """그 사람 한국어 빠르기는 '평온' 대본 녹음에서 잼. ?rate=0 이면 끔, 녹음이 없으면 안 함."""
    from app import live
    from pipeline import profile as prof
    from pipeline import speech_rate as SR
    monkeypatch.setattr(prof, "profile_dir", lambda n: tmp_path / n)
    text = prof.ENROLL_SCRIPT["neutral"]["text"]
    n = SR.count_syllables(text, "ko")
    (tmp_path / "빠른사람" / "clips").mkdir(parents=True)
    speech = voice(dur=n / 7.0)                                    # 7 음절/초로 읽은 셈
    sf.write(tmp_path / "빠른사람" / "clips" / "neutral_0.wav",
             np.concatenate([np.zeros(SR_PAD, np.float32), speech, np.zeros(SR_PAD, np.float32)]), SR_KO)
    ko = SR.profile_ko_rate("빠른사람")
    assert abs(ko - 7.0) < 0.5
    loud = speech + 0.05 * np.random.default_rng(0).standard_normal(len(speech)).astype(np.float32)   # 녹음 검사 탈락할 잡음
    sf.write(tmp_path / "빠른사람" / "clips" / "neutral_1.wav", loud, SR_KO)
    assert SR.profile_ko_rate("빠른사람") == ko                         # 탈락한 녹음은 빠르기 잴 때도 뺌
    rm, st = live._rate_match("빠른사람", None)
    assert rm is not None and abs(rm.target - SR.EN_NORM * ko / SR.KO_NORM) < 1e-9
    assert live._rate_match("빠른사람", "0") == (None, None)
    monkeypatch.setenv("MYVOICE_RATE_MATCH", "0")
    assert live._rate_match("빠른사람", None) == (None, None)
    assert live._rate_match("빠른사람", "1")[0] is not None
    monkeypatch.delenv("MYVOICE_RATE_MATCH")
    assert live._rate_match("녹음없는사람", None) == (None, None)
    assert live._rate_match("빠른사람", None, "zh") == (None, None)       # 중국어는 기준 빠르기가 없어 안 맞춤


def test_live_lang_choice(monkeypatch):
    """?lang=zh 면 Gemini 에 중국어로 통역하라고 하고, 모르는 언어는 목소리 모델을 올리기 전에 거절 (12-08).
    앱(live.js LANG)과 서버(LANGS)의 언어 목록이 같아야 함 (일본어·스페인어·프랑스어·독일어 추가)."""
    from app import live
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import live_translate as LT
    loaded = []
    monkeypatch.setattr(live, "new_vc", lambda profile: loaded.append(profile))
    with TestClient(S.app).websocket_connect("/ws/live?profile=이현서&lang=it") as ws:
        m = ws.receive_json()
    assert m["type"] == "error" and m["code"] == "lang" and "it" in m["message"] and "일본어 ja" in m["message"] and not loaded
    assert set(live.LANGS) == {"en", "zh", "ja", "es", "fr", "de"}
    import re
    js = (Path(__file__).parents[1] / "app/mobile/js/screens/live.js").read_text(encoding="utf-8")
    block = js[js.index("const LANG = {"):js.index("};", js.index("const LANG = {"))]
    assert set(re.findall(r"^\s+(\w+): \{ name", block, re.M)) == set(live.LANGS)
    zh = LT.live_config("zh")
    assert zh.translation_config.target_language_code == "zh" and not zh.system_instruction
    assert LT.live_config("en").translation_config.target_language_code == "en"


def test_live_switch_lang_midway(monkeypatch):
    """통역 중 {"type":"lang"} → Gemini 세션만 새 언어로 바꿔 끼움 (12-08 사용자: "중간에도 언어를 바꿀 수 있게").
    마이크·목소리 변환 연결은 그대로, 옛 세션은 닫힘, 모르는 언어나 연결 실패는 지금 언어로 계속."""
    import asyncio
    from app import live
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import live_translate as LT

    class FakeVC:
        sr, block, proc_ms = 22050, 5292, []
        push = staticmethod(lambda x, sr: np.zeros(0, np.float32))
        flush = staticmethod(lambda: np.zeros(0, np.float32))

    made = []

    class FakeLT:                                   # 마이크 조각 하나마다 "[언어]" 자막 하나
        def __init__(self, target="en", **k):
            self.target, self.closed, self._q = target, False, asyncio.Queue()
            made.append(self)

        async def __aenter__(self):
            if self.target == "fr":
                raise RuntimeError("연결 실패")
            return self

        async def __aexit__(self, *e):
            self.closed = True
            self._q.put_nowait(("closed", None))

        async def send(self, b):
            self._q.put_nowait(("en", f"[{self.target}]"))

        async def events(self):
            while True:
                k, v = await self._q.get()
                if k == "closed":
                    return
                yield k, v

    monkeypatch.setattr(live, "voice_ready", lambda p, start=False: {"ready": True, "status": "fixed"})
    monkeypatch.setattr(live, "new_vc", lambda p: (FakeVC(), "전용 학습"))
    monkeypatch.setattr(live, "learn_target", lambda p, q: None)
    monkeypatch.setattr(LT, "LiveTranslator", FakeLT)
    chunk = np.full(1600, 8000, "<i2").tobytes()
    with TestClient(S.app).websocket_connect("/ws/live?profile=이현서&gate=0") as ws:
        assert ws.receive_json()["lang"] == "en"
        ws.send_bytes(chunk)
        assert ws.receive_json() == {"type": "en", "text": "[en]"}
        ws.send_text(json.dumps({"type": "lang", "lang": "ja"}))
        m = ws.receive_json()
        assert m["type"] == "lang" and m["ok"] and m["lang"] == "ja"
        assert made[0].closed and len(made) == 2
        ws.send_bytes(chunk)
        assert ws.receive_json() == {"type": "en", "text": "[ja]"}
        for bad in ("it", "fr"):                    # 모르는 언어 · 새 세션 연결 실패 → 일본어 그대로
            ws.send_text(json.dumps({"type": "lang", "lang": bad}))
            m = ws.receive_json()
            assert m["type"] == "lang" and not m["ok"] and m["lang"] == "ja" and m["message"]
        ws.send_bytes(chunk)
        assert ws.receive_json() == {"type": "en", "text": "[ja]"}
    assert [x.target for x in made] == ["en", "ja", "fr"] and made[1].closed


SR_KO = 16000
SR_PAD = 8000


def test_speech_rate_noise_and_split_words():
    """12-08 검토에서 나온 두 가지: 잡음이 섞여도 말한 시간이 늘지 않음 · 자막이 낱말 중간에서 끊겨 와도 음절을 더 세지 않음."""
    from pipeline import speech_rate as SR
    t = np.arange(SR_KO * 6) / SR_KO
    y = (voice(130, 6.0, amp=0.2, sr=SR_KO) * (np.sin(2 * np.pi * 0.4 * t) > -0.2)).astype(np.float32)   # 말 · 쉼(약 1초)
    y = np.concatenate([np.zeros(SR_KO, np.float32), y, np.zeros(SR_KO, np.float32)])
    clean = SR.active_seconds(y + 1e-5 * np.random.default_rng(0).standard_normal(len(y)).astype(np.float32), SR_KO)
    noisy = SR.active_seconds(y + 0.01 * np.random.default_rng(1).standard_normal(len(y)).astype(np.float32), SR_KO)
    assert 3.0 < clean < 5.0 and abs(noisy - clean) < 0.1 * clean          # 예전 방식은 잡음까지 세서 8초 전부
    a, b = SR.RateMatcher(3.5), SR.RateMatcher(3.5)
    for piece in ("Next Tues", "day after", "noon, I have an appoint", "ment."):
        a.add_text(piece)
    b.add_text("Next Tuesday afternoon, I have an appointment.")
    assert a.syl == b.syl == SR.count_syllables("Next Tuesday afternoon, I have an appointment.", "en")


def test_profile_ref_rebuilt_when_denoise_rule_changes(tmp_path, monkeypatch):
    """참조 음성은 잡음 정리 기준과 같이 기록해 두고, 기준이 바뀌면 다시 만든다 (깨끗한 녹음만 있으면 그대로)."""
    from app import live
    from pipeline import voice_learn as VL
    config.PROFILE_DIR = tmp_path
    t = np.arange(SR_KO * 6) / SR_KO
    v = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(np.float32)
    d = tmp_path / "기준" / "clips"
    d.mkdir(parents=True)
    sf.write(d / "neutral_0.wav", v + 0.003 * np.random.default_rng(0).standard_normal(len(t)).astype(np.float32), SR_KO)
    snr = VL.quality(sf.read(d / "neutral_0.wav")[0], SR_KO)["snr_db"]
    out = Path(live._profile_ref("기준"))
    stamp = out.with_name("vc_ref.json")
    assert json.loads(stamp.read_text())["denoise_below"] == VL.DENOISE_BELOW_DB
    m0 = out.stat().st_mtime_ns
    live._profile_ref("기준")
    assert out.stat().st_mtime_ns == m0                                     # 같은 기준이면 그대로 씀
    stamp.unlink()                                                          # 기록 없는 예전 참조 + 깨끗한 녹음 → 그대로 + 기록만
    live._profile_ref("기준")
    assert out.stat().st_mtime_ns == m0 and stamp.exists()
    monkeypatch.setattr(VL, "DENOISE_BELOW_DB", snr + 5)                   # 기준이 바뀌어 이 녹음도 정리 대상 → 다시 만듦
    live._profile_ref("기준")
    assert out.stat().st_mtime_ns != m0 and json.loads(stamp.read_text())["denoise_below"] == snr + 5


def test_denoise_only_when_noisy(tmp_path):
    """등록 녹음은 잡음이 심할 때(DENOISE_BELOW_DB 미만)만 정리, test2 정도(22~26 dB)는 손대지 않음."""
    from pipeline import voice_learn as VL
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(SR // 2, np.float32), voice(dur=3.0), np.zeros(SR // 2, np.float32)])
    n = rng.standard_normal(len(y)).astype(np.float32)

    def at(db):                                    # 잡음 크기를 맞춰 SNR 이 db 근처가 되게
        g = 0.01
        for _ in range(6):
            g *= 10 ** ((VL.quality(y + g * n)["snr_db"] - db) / 20)
        return y + g * n

    for db, cleaned in ((VL.DENOISE_BELOW_DB + 6, False), (VL.DENOISE_BELOW_DB - 4, True)):
        z = at(db)
        sf.write(tmp_path / "c.wav", z, SR)
        got = VL.load_enroll(tmp_path / "c.wav")
        if cleaned:
            assert VL.quality(got)["snr_db"] > VL.quality(z)["snr_db"] + 3
        else:
            assert np.abs(got - z).max() < 1e-3                    # 그대로 (wav 저장 반올림만)
    assert len(VL.load_enroll(tmp_path / "c.wav", 8000)) == len(z) // 2


def test_dub_chunks_lines_fit_and_diar_score():
    """영상 더빙 (12-08): 낱말 → 조각(쉼에서 자름) → 같은 사람 문장 · 자리보다 길면 빠르게(최대 1.25배) · 화자 나누기 채점."""
    import importlib.util
    from pipeline import dub
    words = [{"start": 0.0, "end": 0.4, "w": " 안녕", "seg": 0}, {"start": 0.45, "end": 0.9, "w": "하세요", "seg": 0},
             {"start": 1.5, "end": 2.0, "w": " 네", "seg": 0},           # 0.6초 쉼 → 새 조각
             {"start": 2.05, "end": 2.5, "w": " 반가워요", "seg": 1}]    # whisper 문장은 바뀌었지만 거의 안 쉼 → 같은 조각
    ch = dub.chunks_of(words)
    assert [(c["start"], c["end"]) for c in ch] == [(0.0, 0.9), (1.5, 2.5)] and ch[0]["text"] == "안녕하세요"
    ch2 = dub.chunks_of(words, [0, 0, 1, 1])                           # 사람이 바뀌는 곳에서도 자름
    assert [(c["start"], c["spk"]) for c in ch2] == [(0.0, 0), (1.5, 1)]
    ws = [{"start": t, "end": t + 0.3, "w": "x", "seg": 0} for t in np.arange(0, 6, 0.4)]
    lab = [0] * 5 + [1] + [0] * 4 + [1] * 5                             # 0.3초 끼어든 1 → 0, 뒤쪽 2초 이어진 1 은 그대로
    assert dub._smooth(ws, lab) == [0] * 10 + [1] * 5
    lines = dub.lines_of(ch + [{"start": 3.0, "end": 4.0, "text": "또", "seg": 2}], [0, 1, 1])
    assert [(L["spk"], L["start"], L["end"]) for L in lines] == [(0, 0.0, 0.9), (1, 1.5, 4.0)]
    sr = 22050
    y = np.sin(2 * np.pi * 200 * np.arange(sr * 2) / sr).astype(np.float32)
    z, r = dub.fit(y, sr, 1.0)                                          # 2초 → 1초 자리: 1.25배까지만
    assert r == 1.25 and abs(len(z) / sr - 1.6) < 0.05
    z, r = dub.fit(y, sr, 3.0)
    assert r == 1.0 and len(z) == len(y)
    spec = importlib.util.spec_from_file_location("dub_eval", Path(__file__).parents[1] / "scripts" / "dub_eval.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    truth = [{"start": 0.0, "end": 2.0, "spk": "A"}, {"start": 2.5, "end": 4.0, "spk": "B"}]
    d = E.diar_score(truth, [{"start": 0.0, "end": 2.0, "spk": 1}, {"start": 2.5, "end": 4.0, "spk": 0}], 4.5)
    assert d["acc"] == 100.0 and d["found"] == 2 and d["map"] == {1: "A", 0: "B"}
    d = E.diar_score(truth, [{"start": 0.0, "end": 4.0, "spk": 0}], 4.5)  # 한 사람으로 몰면 긴 쪽만 맞음
    assert d["found"] == 1 and 50 < d["acc"] < 60


def test_dub_squeeze_pauses():
    """더빙 자리 맞추기 (12-08): 문장 안 1초 쉼 → 0.25초로 줄임 (소리 부분은 그대로)."""
    from pipeline import dub
    sr = 22050
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    y = np.concatenate([tone, np.zeros(sr, np.float32), tone])
    z = dub.squeeze(y, sr)
    assert abs(len(z) / sr - 2.25) < 0.08


def test_dub_page_timeline_and_wrong_spans(tmp_path):
    """더빙 들어 보기 페이지 (12-08): 찾은 번호 ↔ 정답 이름 짝으로 줄을 만들고, 정답과 다른 사람을 붙인 곳만 '틀린 곳'.
    정답에 없는 찾은 사람은 따로 한 줄. 대사 글은 페이지에 그대로(이스케이프) 들어감."""
    import json
    from pipeline import dub_page
    d = tmp_path / "dub" / "sc"
    (tmp_path / "dub_scenes" / "sc").mkdir(parents=True)
    d.mkdir(parents=True)
    truth = {"speakers": {"A": "x", "B": "y"}, "turns": [{"start": 0.0, "end": 2.0, "spk": "A"}, {"start": 2.0, "end": 4.0, "spk": "B"}]}
    (tmp_path / "dub_scenes" / "sc" / "truth.json").write_text(json.dumps(truth))
    res = {"seconds": 4.0, "target": "en", "times": {"total": 9.0}, "speakers": {"0": {"talk_s": 2.5}, "1": {"talk_s": 1.5}, "2": {"talk_s": 0.0}},
           "chunks": [{"start": 0.0, "end": 2.5, "spk": 0, "text": "<b>안녕</b>"}, {"start": 2.5, "end": 4.0, "spk": 1, "text": "네"}],
           "lines": [{"start": 0.0, "end": 2.5, "spk": 0, "text": "<b>안녕</b>", "tr": "Hi", "dub_at": 0.0, "dub_s": 1.0, "rate": 1.0}],
           "diar": {"emb": "ecapa+wespeaker", "th": 0.68}}
    (d / "lines.json").write_text(json.dumps(res))
    (d / "eval.json").write_text(json.dumps({"diar": {"acc": 87.5, "map": {"0": "A", "1": "B"}}}))
    rows, mp = dub_page._rows(res, json.loads((d / "eval.json").read_text()), truth)
    assert [r["label"] for r in rows] == ["A", "B"] and mp == {0: "A", 1: "B"}
    assert dub_page._wrong(res, truth, mp) == [[2.0, 2.5]]          # 2.0~2.5초: 정답 B 인데 A(찾은 0)로 붙임
    res["chunks"].append({"start": 3.5, "end": 4.0, "spk": 2, "text": "음"})
    rows, _ = dub_page._rows(res, {"diar": {"map": {"0": "A", "1": "B"}}}, truth)
    assert rows[-1]["label"] == "사람 2" and rows[-1]["truth"] is None
    page = dub_page.write(d).read_text()
    assert "&lt;b&gt;안녕&lt;/b&gt;" in page and "<b>안녕</b>" not in page.split('id="data">')[0]
    assert "<\\/b>" in page                                          # JSON 안 '</' 가 스크립트를 끝내지 않게
    assert (tmp_path / "dub" / "index.html").exists() is False
    assert dub_page.index(tmp_path / "dub").exists()


def test_dub_subtitles_and_nonspeech_mask(tmp_path):
    """더빙 (12-08): 자막 파일(vtt · srt) 시각 형식 · 빈 글은 건너뜀 · 받아 적은 말 자리는 0 (웃음 같은 나머지만 남김)."""
    from pipeline import dub
    dub.subtitles([(1.0, 2.5, "Hi"), (3.0, 3.1, "  "), (61.25, 62.0, "Bye")], tmp_path / "s.vtt")
    v = (tmp_path / "s.vtt").read_text()
    assert v.startswith("WEBVTT") and "00:00:01.000 --> 00:00:02.500" in v and "00:01:01.250 --> 00:01:02.000" in v
    assert v.count("-->") == 2
    dub.subtitles([(1.0, 1.2, "Hi")], tmp_path / "s.srt")
    srt = (tmp_path / "s.srt").read_text()
    assert srt.startswith("1\n00:00:01,000 --> 00:00:01,500")       # 0.5초보다 짧으면 0.5초로
    sr = 1000
    m = dub.nonspeech_mask([{"start": 2.0, "end": 3.0}], 5 * sr, sr)
    assert m[int(2.5 * sr)] == 0 and m[int(4.5 * sr)] == 1 and m[int(0.5 * sr)] == 1


def test_dub_slots_and_budget():
    """더빙 (12-08): 문장 자리 = 다음 대사 시작 + 1초 − 0.1 (마지막은 영상 끝) · 다시 통역할 때 낱말 수 한도."""
    from pipeline import dub
    lines = [{"start": 0.0}, {"start": 2.0}, {"start": 5.0}]
    assert [round(x, 2) for x in dub.slots_of(lines, 8.0)] == [2.9, 3.9, 3.0]
    n, unit = dub.budget("en", 2.0)
    assert unit == "words" and n == int(2.0 * 2.6 * dub.MAX_RATE)
    assert dub.budget("zh", 2.0)[1] == "Chinese characters" and dub.budget("en", 0.1)[0] == 2


def test_dub_jobs_upload_chunks_queue_and_files(tmp_path, monkeypatch):
    """앱의 영상 더빙 (12-08): 조각으로 올리기(순서 확인) → 줄 서기 → 따로 띄운 작업이 끝나면 결과 · 파일.
    남의 더빙은 안 보이고, 정해진 결과 파일만 내려받을 수 있다. (작업 프로세스는 가짜, ffprobe 없이)"""
    import sys
    import time as _t
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app import accounts, dub_jobs as DJ
    monkeypatch.setattr(DJ, "DIR", tmp_path / "jobs")
    monkeypatch.setattr(accounts, "me", lambda tok: {"email": {"t1": "a@x.y", "t2": "b@x.y"}[tok]} if tok in ("t1", "t2")
                        else (_ for _ in ()).throw(accounts.AuthError("다시 로그인해 주세요", 401)))
    monkeypatch.setattr(DJ, "_duration", lambda p: 12.5)
    monkeypatch.setattr(DJ, "_has_audio", lambda p: True)
    fake = tmp_path / "fake_job.py"
    fake.write_text(
        "import json,sys,pathlib\n"
        "d=pathlib.Path(sys.argv[1]); o=d/'out'; (o/'speakers').mkdir(parents=True)\n"
        "(o/'dubbed.mp4').write_bytes(b'mp4'); (o/'speakers'/'spk0_track.m4a').write_bytes(b'a')\n"
        "(d/'result.json').write_text(json.dumps({'seconds':12.5,'speakers':[{'id':0}],'lines':[]}))\n"
        "(d/'status.json').write_text(json.dumps({'stage':'done','done':1,'total':1}))\n")
    monkeypatch.setattr(DJ, "_runner_cmd", lambda d: [sys.executable, str(fake), str(d)])
    app = FastAPI()
    app.include_router(DJ.router)
    c = TestClient(app)
    H = {"Authorization": "Bearer t1"}
    form = {"idx": "0", "total": "2", "name": "드라마 1화.mp4", "size": "6", "lang": "ja", "consent": "1"}
    assert c.post("/api/dub/upload", data={**form, "consent": ""}, files={"file": ("b", b"abc")}, headers=H).status_code == 400
    assert c.post("/api/dub/upload", data={**form, "name": "x.txt"}, files={"file": ("b", b"abc")}, headers=H).status_code == 400
    assert c.post("/api/dub/upload", data=form, files={"file": ("b", b"abc")}).status_code == 401
    r = c.post("/api/dub/upload", data=form, files={"file": ("b", b"abc")}, headers=H).json()
    jid = r["id"]
    bad = c.post("/api/dub/upload", data={"idx": "0", "total": "2", "id": jid}, files={"file": ("b", b"zzz")}, headers=H)
    assert bad.status_code == 409 and bad.json()["expect"] == 1                 # 같은 조각을 두 번 → 다음 번호 알려 줌
    assert c.post("/api/dub/upload", data={"idx": "1", "total": "2", "id": jid}, files={"file": ("b", b"def")},
                  headers={"Authorization": "Bearer t2"}).status_code == 404     # 남의 작업에 이어 올리기 안 됨
    r = c.post("/api/dub/upload", data={"idx": "1", "total": "2", "id": jid}, files={"file": ("b", b"def")}, headers=H).json()
    assert r["status"] in ("queued", "running", "done") and (DJ.DIR / jid / "input.mp4").read_bytes() == b"abcdef"
    for _ in range(100):
        j = c.get(f"/api/dub/{jid}", headers=H).json()
        if j["status"] == "done":
            break
        _t.sleep(0.05)
    assert j["status"] == "done" and j["pct"] == 100 and j["result"]["seconds"] == 12.5 and j["lang"] == "ja"
    assert [x["id"] for x in c.get("/api/dub", headers=H).json()["jobs"]] == [jid]
    assert c.get("/api/dub", headers={"Authorization": "Bearer t2"}).json()["jobs"] == []
    assert c.get(f"/api/dub/{jid}", headers={"Authorization": "Bearer t2"}).status_code == 404
    assert c.get(f"/api/dub/{jid}/file/dubbed.mp4").content == b"mp4"
    assert c.get(f"/api/dub/{jid}/file/orig").content == b"abcdef"
    assert "드라마_1화_ja.mp4" in c.get(f"/api/dub/{jid}/file/dubbed.mp4?dl=1").headers["content-disposition"] or \
        "_ja.mp4" in c.get(f"/api/dub/{jid}/file/dubbed.mp4?dl=1").headers["content-disposition"]
    assert c.get(f"/api/dub/{jid}/file/job.json").status_code == 404           # 정해진 파일만
    assert c.get(f"/api/dub/{jid}/file/../job.json").status_code == 404
    assert c.delete(f"/api/dub/{jid}", headers=H).json()["ok"] and not (DJ.DIR / jid).exists()


def test_vc_stream_fades_out_when_speech_stops():
    """말이 끝나 조용해질 때 뚝 끊기지(퍽) 않고 직전 조각이 이어서 낼 소리를 서서히 줄여 내보냄 (모델 없이)."""
    import torch
    from pipeline.vc_stream import StreamVC, VCParams
    vc = object.__new__(StreamVC)
    vc.torch, vc.p, vc.device, vc.sr = torch, VCParams(block_time=0.24, out_gain=0.7), torch.device("cpu"), 22050
    vc.reset()
    vc.sr_in = 24000
    vc.sola[:] = 0.5                                   # 직전 조각이 이어서 낼 소리
    quiet = np.zeros(vc.block // vc.zc * 480, np.float32)
    out = vc._step(quiet)
    n = vc.sola_buf
    assert len(out) == vc.block
    assert abs(out[0] - 0.35) < 1e-3                   # 0.5 × out_gain 0.7 에서 시작해서
    assert np.all(np.diff(out[:n]) <= 1e-6) and out[n - 1] < 0.01 and not out[n:].any()   # 서서히 0 으로
    assert not vc.sola.any() and vc.n_silent == 1
    assert not vc._step(quiet).any()                   # 이어지는 무음은 그대로 0


def test_dub_empty_gemini_line_keeps_original():
    """Gemini 가 말 없이 무음만 준 대사('음...', 웃음) → 더빙하지 않고 원래 소리 그대로 (자리 차지·다음 대사 밀기 막기)."""
    from pipeline import dub
    quiet = np.full(24000 * 8, 0.002, np.float32)                      # 12-09 실제: 최고값 0.002 · 7~9초 · 받아쓰기 없음
    speech = (0.4 * np.sin(np.arange(24000) / 24000 * 2 * np.pi * 200)).astype(np.float32)
    assert dub.empty_dub({"y": quiet, "out": ""})
    assert dub.empty_dub({"y": quiet, "out": "Hmm."})                  # 글이 있어도 소리가 없으면
    assert dub.empty_dub({"y": speech, "out": "  "})                   # 소리가 있어도 글이 없으면
    assert not dub.empty_dub({"y": speech, "out": "Nice to meet you."})
    assert not dub.empty_dub({"y": np.zeros(0, np.float32), "out": ""})   # 통역 실패(빈 소리)는 따로 처리
    assert not dub.empty_dub({"y": quiet, "out": "", "keep": True})       # 이미 그대로 둘 대사


def test_ft_voice_renamed_and_uses_phone_ref(tmp_path, monkeypatch):
    """12-09: 전용 학습 목소리 이름 이현서_ft → 이현서 (옛 이름으로 불러도 같은 목소리, 같은 이름으로 녹음 덧붙이기는 막음).
    profiles/이현서/ft_voice/{ref.wav, tune.pt} 가 있으면 그 참조 + 조절값 (휴대폰 평온 녹음 + 참조 조절: WavLM 86.5 → 95.0),
    없으면 예전처럼 코퍼스 C3 참조. MYVOICE_VC_REF 로 직접 정하면 조절값 없이 그 참조."""
    from app import live
    from app import server as S
    from fastapi.testclient import TestClient
    from pipeline import profile
    monkeypatch.setattr(config, "PROFILE_DIR", tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "ft_model.pth").write_bytes(b"")
    (run / "config.yml").write_text("")
    monkeypatch.setenv("MYVOICE_VC_RUN", str(run))
    monkeypatch.delenv("MYVOICE_VC_REF", raising=False)
    d = tmp_path / "이현서"
    d.mkdir()
    assert profile.profile_dir("이현서_ft") == d
    ck, cfg, ref, kind, tune = live._voice("이현서")
    assert ck == str(run / "ft_model.pth") and ref.endswith("C3_001.wav") and tune is None and kind == "전용 학습"

    fv = d / "ft_voice"
    fv.mkdir()
    sf.write(fv / "ref.wav", voice(200, 1.0), SR)
    for name in ("이현서", "이현서_ft"):                     # 조절값이 아직 없으면 참조만
        assert live._voice(name)[2:] == (str(fv / "ref.wav"), "전용 학습", None)
    (fv / "tune.pt").write_bytes(b"x")
    for name in ("이현서", "이현서_ft"):
        assert live._voice(name)[2:] == (str(fv / "ref.wav"), "전용 학습 + 참조 조절", str(fv / "tune.pt"))
    monkeypatch.setenv("MYVOICE_VC_REF", "/x/ref.wav")
    assert live._voice("이현서")[2:] == ("/x/ref.wav", "전용 학습", None)

    assert live.voice_ready("이현서_ft") == {"ready": True, "status": "fixed"}
    assert live.learn_target("이현서", "1") is None and live.learn_target("이현서_ft", "1") is None
    c = TestClient(S.app)
    for name in ("이현서", "이현서_ft"):                     # '이현서'는 흔한 이름: 전용 목소리 폴더에 다른 녹음이 섞이면 안 됨
        r = c.post("/api/enroll/build", data={"name": name})
        assert r.status_code == 400 and "전용" in r.json()["error"]
    r = c.post("/api/enroll/clip", data={"name": "이현서", "emotion": "neutral"},
               files={"file": ("a.wav", open(fv / "ref.wav", "rb"), "audio/wav")})
    assert r.status_code == 400 and "전용" in r.json()["error"] and not (d / "clips").exists()
