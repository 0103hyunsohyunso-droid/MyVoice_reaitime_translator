# MyVoice Translator
**내 목소리로 말하는 실시간 통역 AI** (POSTECH 종합설계, 이현서)

한국어로 말하면 말이 다 끝나기 전에 영어(또는 중국어·일본어·스페인어·프랑스어·독일어)가 **내 목소리로** 나와요.
목소리는 **1분만 녹음**하면 만들 수 있어요. 처음 보는 사람 목소리도 돼요.

- 지금 버전은 **v2**(동시통역 + 1분 녹음 목소리)이고, 브랜치는 `v2/s2st-compare`예요.
- 처음 버전 **v1**(차례 통역 + XTTS)의 설명은 아래 [v1](#v1-처음-버전-차례-통역--xtts) 부분에 그대로 남겨 두었어요.
- 최종 발표 자료: [docs/MyVoice_final_presentation.pdf](docs/MyVoice_final_presentation.pdf) (공개본: 소리·영상, 드라마 장면, 학번, 회의·서버 주소는 뺐어요)

## v2 한눈에 보기

```
휴대폰 앱 마이크 ─(WebSocket /ws/live, 16kHz)─▶ 서버 (RunPod RTX 4090)
  ▶ Gemini Live 통역 (gemini-4-live-translate): 한국어 말소리 → 영어 말소리 (?lang=zh·ja·es·fr·de 면 그 언어). 말하는 도중부터 시작
  ▶ (영어만) 말 빠르기 맞추기: 그 사람의 한국어 빠르기에 맞춰 0.92~1.08배
  ▶ 실시간 목소리 변환 (Seed-VC xlsr-tiny, 0.24초 단위): 통역된 말소리 → 고른 사람의 목소리
 ◀─ 소리 조각 스트리밍 ─ 휴대폰에서 바로 재생
```

### 새 목소리 만들기 (약 2분)
1. 앱에서 대본을 읽으며 **1분** 녹음하고 **목소리 만들기**를 눌러요.
2. 서버가 바로 **목소리 맞추기**를 해요. 약 50초 걸려요.
3. 맞추기가 끝나야 그 목소리를 쓸 수 있어요. 그 전에는 목록에 '맞추는 중'으로 보여요.
   - 맞추기에 실패하면 그 목소리를 고를 때 다시 맞춰요.
   - 3번 실패하면 다시 녹음하라고 알려 줘요.

**목소리 맞추기는 이렇게 해요.** (`pipeline/ref_tune.py`)
- Seed-VC는 "이 사람처럼 말해" 하는 **예시 소리**(참조)를 보고 목소리를 바꿔요.
- 맞추기는 모델 자체는 그대로 두고, 이 예시 소리의 특징만 120번에 걸쳐 조금씩 고쳐요.
  - 목표는 바꾼 목소리의 **목소리 지문**(ECAPA)을 1분 녹음 전체의 지문에 가깝게 만드는 거예요.
  - 모델을 처음부터 학습하는 게 아니라서 1분 안에 끝나요.
- 서버에 이미 올라가 있는 모델로 바로 맞춰요 (`app/live.py`의 `quick_tune`).

### 결과 (2026-12, RTX 4090)
| 무엇을 쟀나 | 결과 |
|---|---|
| 처음 보는 12명의 1분 녹음 목소리가 얼마나 닮았나 (WavLM 점수, 같은 사람 ≈ 97, 남 ≈ 71~76) | 맞추기 전 86.5 → 맞춘 뒤 **93.3** |
| 목소리 만들기를 누른 뒤 쓸 수 있을 때까지 | 341초 → **46~57초** |
| 말이 끝난 때부터 영어 첫 소리까지 (버튼을 누르고 1초 뒤에 말하기, 30번) | 중간값 **−0.65초**로 말이 끝나기 전에 시작, 30번 중 27번 |

- 닮은 정도는 맞추기에 쓰지 않은 다른 잣대(WavLM)로, 맞추기에 쓰지 않은 녹음과 비교해 쟀어요.
- 점검 도구: `scripts/demo_check.py`

### 중국어 모드 (12-08)
- 앱 동시통역 화면 아래 **통역 언어** 버튼 → 목록에서 고름. 서버 연결 주소로는 `/ws/live?lang=zh`.
- Gemini 가 한국어를 중국어로 통역하고, 목소리 변환은 영어와 **같은 모델 · 같은 맞춤 값** 그대로 써요 (중국어용으로 따로 맞추거나 학습하지 않음).
- 처음 보는 12명으로 잰 결과 (`out/zh_exp`, 같은 사람 ≈ 97 · 남 ≈ 71~76):

| | 영어 | 중국어 |
|---|---|---|
| 닮은 정도 (WavLM, 맞춘 뒤) | 93.4 | 94.5 |
| 본인 점수 − 다른 11명 점수 (WavLM / ECAPA) | 29.6 / 58.5 | 26.5 / 57.6 |
| 12명 중 본인이 1등인 사람 (WavLM) | 9 | 12 |
| 받아쓰기 틀린 비율 | 1.6% | 5.4% (3문장 중 한 문장 잘못 들린 경우가 몇 번) |

  - 중국어는 남과 비교해도 점수가 약 4점 높게 나와요 (채점 모델이 한국어 녹음과 중국어 소리를 더 비슷하게 봄). 그래서 '본인 − 남' 으로 보면 영어와 거의 같아요.
  - 중국어 문장으로 다시 맞춰 봐도 한국어 화자 10명은 96.6 → 96.7 로 같아서, 맞추기는 한 번(영어 연습 문장)만 해요.
- 실제 동시통역 (한국어 녹음 10문장 × 3번, 12-08): 말이 끝나기 전에 통역 소리 시작 test4 중국어 30/30 · 영어 23/30, test2 중국어 28/30 · 영어 25/30.
  말 끝 → 첫 소리 가운데 값 중국어 −0.45~−0.49초 · 영어 −0.42~−0.47초.
- 말 빠르기 맞추기는 영어만 해요. Gemini 중국어(1초에 약 3.45음절)는 Gemini 영어(3.28)보다 빠르고, 원래 중국어는 영어보다 1초 음절 수가 적은 언어라 더 빠르게 할 까닭이 없어요.
- 문장 단위 통역(v1 방식)은 영어만 돼요.

### 일본어 · 스페인어 · 프랑스어 · 독일어 (12-08)
- 중국어와 같은 방법(같은 모델 · 영어 연습 문장으로 한 번 맞춤)으로 넣었어요. 연결 주소 `?lang=ja` · `es` · `fr` · `de`.
- Gemini 통역 모델(gemini-4-live-translate)은 한국어 말고도 75개 언어로 통역할 수 있어요 ([지원 언어 목록](https://aistudio.google.com/docs/live-api/live-translate)). 여기서는 4개만 먼저 넣고 재 봤어요.
- 처음 보는 12명, 같은 뜻 3문장 (`out/lang_exp`, 같은 사람 ≈ 97 · 남 ≈ 71~76, 한 번에 6개 언어를 같이 잼):

| | 영어 | 중국어 | 일본어 | 스페인어 | 프랑스어 | 독일어 |
|---|---|---|---|---|---|---|
| 닮은 정도 (WavLM) | 93.3 | 94.7 | 93.6 | 93.8 | 93.5 | 94.4 |
| 본인 − 남 (WavLM) | 29.4 | 26.5 | 25.0 | 26.6 | 26.0 | 25.8 |
| 12명 중 본인이 1등 (WavLM) | 10 | 12 | 11 | 11 | 12 | 11 |
| 본인 − 남 (ECAPA) | 58.2 | 57.6 | 58.6 | 55.5 | 55.1 | 53.5 |
| 받아쓰기 틀린 비율 | 2.2% | 2.6% | 5.0% (글자) | 0.0% | 1.0% | 0.0% |

  - 새 4개 언어 모두 중국어와 같은 수준. 영어보다 '본인 − 남'이 3~4점 낮은 건 채점 모델이 다른 언어에서는 남의 목소리에도 점수를 더 주기 때문 (남 점수 영어 63.9 · 다른 언어 67~69).
  - 영어 화자 2명(ears)은 영어 97~98, 다른 언어 79~87 로 한국어 화자와 반대: 채점 기준 녹음(그 사람 말)과 같은 언어일 때 점수가 높게 나오는 치우침.
- 실제 동시통역 (test4 목소리, 한국어 녹음 10문장 × 3번 = 30번, 12-08, `out/live_multi`). 노트북을 덮어도 되게 Pod 안에서 공개 주소로 돌려서,
  Mac 에서 잰 앞의 숫자보다 전체로 0.2~0.3초 빨라요. 언어끼리 비교만 보세요:

| | 영어 | 일본어 | 스페인어 | 프랑스어 | 독일어 |
|---|---|---|---|---|---|
| 말이 끝나기 전에 통역 소리 시작 | 27/30 | 30/30 | 24/30 | 19/30 | 30/30 |
| 말 끝 → 첫 소리 (가운데 값, 음수 = 끝나기 전) | −0.70초 | −0.74초 | −0.66초 | −0.41초 | −0.74초 |
| 소리 도중 멈춘 문장 (재생 대기 0.15초) | 2/30 | 6/30 | 6/30 | 5/30 | 5/30 |

  - 프랑스어만 조금 늦게 시작해요. Gemini 혼자 잰 것(목소리 변환 없이 10문장)도 프랑스어만 6/10 이라, 목소리 변환 탓이 아니라 Gemini 쪽 차이예요.

### v2 실행
**시연 날 한 번에 (12-08):** `bash runpod/demo_day.sh start <pod-id>` → Pod 켜기 · 서버 켜기 · 점검(6개 언어 연결까지) · 휴대폰 주소까지 한 번에 해요.
멈춘 Pod 이 안 켜지면(빈 GPU 없음) `bash runpod/demo_day.sh new` 로 새로 만들어요 (돈이 들어서 직접 실행할 때만). 끝나면 `bash runpod/demo_day.sh stop <pod-id>`.

하나씩 하려면:
1. Pod를 만들고 설치하는 방법은 아래 v1의 [2. RunPod 시작하기](#2-runpod-시작하기)와 같아요.
2. 서버를 켜요. Mac에서 아래처럼 하면 Gemini 키를 파일에 남기지 않고 넘겨요. 키는 macOS 키체인에 저장해 둬요.
   ```bash
   security find-generic-password -s GEMINI_API_KEY -w | ssh -i ~/.runpod/ssh/runpodctl-ssh-key -p <포트> root@<IP> \
     'read -r GEMINI_API_KEY; export GEMINI_API_KEY; cd /workspace/myvoice && nohup bash runpod/live_server.sh > logs/live_server.log 2>&1 &'
   ```
3. 휴대폰 크롬이나 사파리에서 `https://<pod-id>-8000.proxy.runpod.net/app/`를 열어요.
   - 앱 사용법은 [app/mobile/README.md](app/mobile/README.md)에 있어요.

### v2 주요 파일
| 경로 | 내용 |
|---|---|
| `pipeline/live_translate.py` | Gemini Live 통역 연결 |
| `pipeline/vc_stream.py` | 실시간 목소리 변환 (Seed-VC) |
| `pipeline/ref_tune.py` | 목소리 맞추기 (예시 소리 조절) |
| `pipeline/voice_learn.py` | 맞추기 상태 관리, '쓸수록 닮아 가기'(통역하며 고른 목소리 주인의 말만 모아 다시 학습) |
| `pipeline/speech_rate.py` | 말 빠르기 맞추기 (한국어·영어 기준, 실시간 늘이기·줄이기) |
| `app/live.py` | `/ws/live` 동시통역, 서버 안에서 바로 하는 맞추기 |
| `app/mobile/` | 휴대폰 앱 화면 |
| `scripts/eval_s2st.py` | v1과 v2 통역을 같은 잣대로 채점 |
| `scripts/demo_check.py` | 처음 보는 사람으로 1분 녹음 → 맞추기 → 영어까지 점검 |
| `runpod/demo_day.sh` | 시연 날 Pod 켜기 → 서버 → 점검 → 주소 한 번에 |

### v2 설정 (환경변수)
| 변수 | 기본값 | 설명 |
|---|---|---|
| `GEMINI_API_KEY` | (없음) | 없으면 동시통역이 안 돼요 |
| `MYVOICE_LIVE_MODEL` | `gemini-4-live-translate` | 통역 모델 |
| `MYVOICE_VC_BLOCK` / `MYVOICE_VC_STEPS` | `0.24` / `15` | 목소리 변환 단위(초) / 단계 수 |
| `MYVOICE_LIVE_GATE` | `1` | 말소리가 시작될 때부터 Gemini로 보냄 (첫 소리가 빨라짐) |
| `MYVOICE_ENROLL_TUNE` | `1` | `0`이면 목소리 맞추기를 하지 않음 |
| `MYVOICE_QUICK_TUNE` | `1` | `0`이면 예전처럼 따로 띄워서 맞춤 (약 5분 40초) |
| `MYVOICE_RATE_MATCH` | `1` | 영어 말 빠르기를 그 사람의 한국어 빠르기에 맞춤 (0.92~1.08배). 연결 주소 `?rate=0`으로 끌 수 있음 |
| `MYVOICE_DENOISE_BELOW` | `20` | 등록 녹음의 말소리가 주변 소리보다 이 값(dB)만큼도 크지 않으면 잡음을 정리하고 씀 |

### 개인정보
- 목소리 녹음은 생체 정보라서 이 저장소에 넣지 않아요. `profiles/`, `voice_corpus/`, `test_wavs/`, `*.wav`, `*.m4a`는 git에서 빠져 있어요.
- 다른 사람 목소리를 만들거나 모을 때는 그 사람에게 먼저 동의를 받아 주세요.

---

# v1 (처음 버전): 차례 통역 + XTTS
화자의 감정과 목소리를 보존하는 교차 언어 음성 복제.

한국어로 말하면 → **내 목소리 + 지금의 감정**을 살린 영어 음성이 나와요.

```
[사전 등록] 대본 낭독(감정별 10~20초) → XTTS 조건 벡터 추출 → profiles/<이름>/*.npy
[실시간]
 마이크 ─(WebSocket, 16kHz PCM)─▶ VAD(발화 구간 검출)
   ▶ STT: faster-whisper large-v3-turbo
   ▶ 비언어 특징 추출 ★: 피치(F0)·억양폭·음량·말 속도 → 화자 기준선 대비 변화량
   ▶ 음향 감정 인식 (규칙 기반 + emotion2vec 혼합)
   ▶ 번역: Gemini (감정 힌트 전달 + 텍스트 감정 판단), 3초 안에 답이 없으면 로컬 opus-mt
   ▶ 감정 융합 (음향 65% + 텍스트 35%)
   ▶ XTTS-v2 합성: 감정별 GPT 조건 벡터를 감정 확률로 가중 혼합해 주입 + 음색 벡터 + speed
   ▶ 운율 보정: 출력 피치·말 속도를 재측정해 원 발화 변화에 맞춤(폐루프) + 음량 게인
 ◀─ WAV 청크 스트리밍 ─ 브라우저 재생
```

## 폴더 구조
| 경로 | 내용 |
|---|---|
| `pipeline/` | **핵심 코드** (웹 앱과 스크립트가 함께 씀) |
| ├ `prosody.py` | ★ 핵심 연구: 비언어적 특징 추출과 기준선 대비 변화량 |
| ├ `emotion.py` | 감정 인식 (운율 규칙 / emotion2vec / 혼합) + 텍스트 감정 융합 |
| ├ `tts.py` | XTTS-v2 합성·스트리밍, 조건 벡터 혼합, 운율 보정, 파인튜닝 가중치 적용 |
| ├ `stt.py`, `translate.py`, `vad.py` | 음성→텍스트, 번역, 발화 구간 검출 |
| ├ `profile.py` | 사전 등록 대본, `.npy` 프로필 생성/로드 |
| ├ `engine.py` | 전체 파이프라인 + 단계별 지연 시간 측정 |
| ├ `metrics.py` | 화자 유사도, 감정 전달 정확도, 지연 시간 |
| ├ `corpus.py`, `audio.py` | 학습 데이터(data/corpus) 읽기, 오디오 파일 읽기 공통 함수 |
| └ `config.py` | 전역 설정 (환경변수로 덮어쓰기, 아래 표) |
| `app/` | 웹 앱 (FastAPI + WebSocket, 등록/실시간/평가 화면) |
| ├ `mobile/` | 휴대폰용 앱 화면 → `https://<주소>/app/` (설명: [app/mobile/README.md](app/mobile/README.md)) |
| └ `accounts.py` | 앱 로그인 계정 (비밀번호는 암호화해서 `accounts.json` 에 저장) |
| `scripts/` | 실험 스크립트 (아래 "연구 실험") + `run_server.sh`(서버 실행) + `cli.py`(파일 기반 실험) |
| `runpod/` | RunPod 전용: `setup.sh`(설치) · `env.sh`(환경) · `bg.sh`(백그라운드 실행) · `pack.sh`(업로드용 zip) |
| `data/script.txt` | 목소리 학습용 녹음 대본 (A1~A3, B1~B10, C1~C4, T1) |
| `voice_corpus/` | 원본 녹음 19개 (m4a) — **다시 만들 수 없는 데이터, 백업 필수** |
| `tests/` | GPU 없이 도는 로직 테스트 10개 |
| `archive/` | 예전 Colab 노트북, 정리 전 코드 백업 (지금은 안 씀) |

실행하면 생기는 폴더: `data/corpus/<이름>/`(문장 분할 결과), `models/`(파인튜닝 결과 `ft_*.pth`), `logs/`, `eval_sim*/`(평가 결과).

## 1. 준비물
1. **RunPod** 계정 + 크레딧 (켜져 있는 시간만큼 시간당 과금)
2. **Gemini API 키**: https://aistudio.google.com/apikey (없으면 로컬 번역 모델로만 동작)
3. 이어폰 + 마이크 (출력 소리가 마이크로 다시 들어가지 않게)
4. 녹음 대상자의 **녹음·음성 복제 동의** (시연 후 `profiles/<이름>` 폴더 삭제)

## 2. RunPod 시작하기

### Pod 만들기 (처음 한 번)
**Pods → Deploy** → GPU **RTX 4090** → Template **RunPod PyTorch 2.x**
- Container Disk 30GB, Volume Disk 30GB (`/workspace`)
- Expose HTTP Ports: `8888, 8000`
- Environment Variables: `GEMINI_API_KEY` = 내 키 (키는 **어떤 파일에도 쓰지 않아요**)

> RunPod는 Pod를 **Stop하면 `/workspace` 만 남고 나머지는 지워져요.**
> 그래서 코드·데이터·패키지·모델 캐시는 모두 `/workspace` 에 두도록 설정돼 있어요.
> 쓰지 않을 땐 꼭 **Stop** (켜져 있는 시간만큼 과금).

### 코드 올리고 설치 (처음 한 번)
1. Mac에서 업로드용 파일 만들기: `bash runpod/pack.sh` → `myvoice.zip` (코드 + 대본 + 녹음 19개)
2. Pod의 **Connect → Jupyter Lab** → 왼쪽 파일 창에서 `/workspace` 로 `myvoice.zip` 끌어다 놓기
3. Jupyter Lab의 **Terminal**:
   ```bash
   cd /workspace && unzip -o myvoice.zip && cd myvoice
   bash runpod/setup.sh        # 3~5분
   source runpod/env.sh
   python -m pytest            # 10 passed 나오면 OK
   ```

### Pod를 껐다 켰을 때
```bash
cd /workspace/myvoice && bash runpod/setup.sh && source runpod/env.sh   # 30초 안쪽
```

## 3. 웹 앱 실행 (시연)
```bash
bash scripts/run_server.sh                                            # 기본 XTTS
MYVOICE_XTTS_FT=models/ft_all_dec.pth bash scripts/run_server.sh      # 파인튜닝 목소리
```
*Connect → HTTP Service [8000]* 주소(`https://<pod-id>-8000.proxy.runpod.net`)를 **크롬**으로 열기. 마이크는 HTTPS에서만 동작해요.

사용 순서:
1. **① 사전 등록**: 이름 입력 → 감정별 대본을 지시대로 읽고 녹음 → *프로필 생성*
2. **② 실시간 번역**: 프로필 선택 → *시작* → 한국어로 말하고 0.6초 멈추면 영어 음성 재생
   - 카드에 원문/번역/감정 확률/피치·음량·속도 변화/단계별 지연 시간이 표시돼요
   - *감정·운율 반영*을 끄면 비교군(평온한 목소리, 운율 전이 없음)으로 합성 → A/B 비교용
   - 감정 드롭다운: 시연 안전장치(인식이 틀릴 때 수동 지정)
3. **③ 평가 지표**: 화자 유사도·감정 전달 정확도·평균/p90 지연 → CSV 다운로드

## 4. 연구 실험 (목소리 유사도)
오래 걸리는 작업은 `runpod/bg.sh` 로 돌리면 브라우저를 닫아도 계속 돌아가요. 로그는 `tail -f logs/<이름>.log`.

```bash
# 1) 녹음 19개 → 문장 단위 학습 데이터 (1~2분) → data/corpus/hyunseo/
python scripts/prep_corpus.py

# 2) GPT 파인튜닝 (4090 기준 10분 안쪽) → models/ft_all.pth
bash runpod/bg.sh ft_all python scripts/finetune_xtts.py --tag all --epochs 10
#    데이터 양 비교:  --minutes 1 / 3 / 5 / 10  (--tag 는 자동으로 1m, 3m …)

# 3) HiFi-GAN 디코더 파인튜닝 → models/ft_all_dec.pth
#    (실험 결과: mel 손실은 줄지만 목소리 유사도가 떨어짐 → 현재는 디코더 학습 없는 ft_all 권장)
bash runpod/bg.sh ft_all_dec python scripts/finetune_decoder.py --gpt models/ft_all.pth --tag all_dec

# 4) 목소리 유사도 평가 (0% = XTTS 내장 화자 중 나와 가장 비슷한 사람, 100% = 실제 내 녹음)
bash runpod/bg.sh eval3 python scripts/eval_similarity.py --ft models/ft_all.pth models/ft_all_dec.pth --out eval_sim3

# 5) 데이터 양 비교: 1/3/5/10분으로 각각 학습 + 평가 한 번에 (약 40분)
bash runpod/bg.sh data_amount bash scripts/data_amount.sh
```
- 학습 중간 체크포인트(실행 하나에 수 GB)는 `~/myvoice_runs/<태그>` 에 쌓여요. 영구 볼륨을 아끼려고 Pod를 끄면 지워지는 곳에 두고, 최종 결과만 `models/` 에 남겨요. 디스크가 부족하면 `rm -rf ~/myvoice_runs/<태그>`.
- 학습이 끝났는데 프로세스가 멈춰 있으면: `python scripts/finetune_xtts.py --export_only ~/myvoice_runs/<태그>`

감정 인식 실험:
```bash
python scripts/eval_personal.py --dir test_wavs   # 시험 녹음(평/기/슬/화*.m4a)으로 방법별 정확도
python scripts/eval_emotion.py                    # 등록 음성으로 빠른 1차 점검
```

파이프라인 전체 평가 (감정 반영 켬/끔 비교):
```bash
# test_wavs/ 에 happy_01.wav, sad_01.wav … 처럼 '정답감정_번호.wav'로 저장
python scripts/cli.py batch --name 이현서 --dir test_wavs --csv result.csv
```
웹 앱의 화자 유사도는 합성에 쓴 XTTS 인코더로 재기 때문에 점수가 후하게 나와요. 보고서에는 `eval_similarity.py`(독립 모델 ECAPA·WavLM) 값을 쓰세요.

## 5. 설정 (환경변수)
| 변수 | 기본값 | 설명 |
|---|---|---|
| `GEMINI_API_KEY` | (없음) | Pod 설정에서 넣기. 없으면 로컬 번역만 사용 |
| `MYVOICE_XTTS_FT` | (없음) | 파인튜닝 가중치(`models/ft_*.pth`). 비우면 기본 XTTS-v2 |
| `MYVOICE_TRANSLATOR` | `gemini` | `gemini` / `openai`(+`OPENAI_API_KEY`) / `local`(opus-mt) / `echo`(테스트) |
| `MYVOICE_GEMINI_MODEL` | `gemini-flash-lite-latest` | Gemini 모델 |
| `MYVOICE_WHISPER` | `large-v3-turbo` | `small` 로 바꾸면 빠르지만 정확도 하락 |
| `MYVOICE_EMOTION` | `hybrid` | `prosody`(규칙) / `emotion2vec` / `hybrid`(둘 혼합, `MYVOICE_HYBRID_W`=0.6) |
| `MYVOICE_STREAM` | `1` | 청크 단위 스트리밍 재생 (`0` 이면 전체 합성 후 재생) |
| `MYVOICE_PITCH_TRANSFER` / `MYVOICE_RATE_TRANSFER` | 0.7 / 0.6 | 운율 전이 강도 (0~1) |
| `MYVOICE_PROFILE_DIR` / `MYVOICE_MODEL_DIR` / `MYVOICE_CORPUS_DIR` | `profiles/` / `models/` / `data/corpus/` | 데이터 위치 |
| `MYVOICE_RUN_DIR` | `~/myvoice_runs` | 학습 중간 체크포인트 위치 |
| `MYVOICE_ACCOUNTS` | `accounts.json` (프로필 폴더 옆) | 앱 계정 파일. 업로드용 zip(pack.sh)에는 들어가지 않아요 |
| `MYVOICE_CORS` | 설치형 앱·localhost만 | 다른 주소에서 띄운 앱 화면이 서버 API를 부를 수 있게 허용할 주소(정규식) |

## 6. Mac에서 테스트만 돌리기 (GPU 없이)
```bash
pip install numpy librosa soundfile fastapi httpx pytest python-multipart uvicorn
python -m pytest
```

## 라이선스 주의
XTTS-v2는 Coqui Public Model License(비상업)예요. 학교 과제·연구 시연은 괜찮지만 상업적으로 쓸 수는 없어요.
