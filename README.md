# MyVoice Translator
**나의 목소리로 말하는 실시간 번역 AI** — 화자의 감정과 목소리를 보존하는 교차 언어 음성 복제 (POSTECH 종합설계, 이현서)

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
