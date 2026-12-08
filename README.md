# Meeting Notes — 로컬 AI 회의록

외부 서버·유료 API 없이 **내 PC에서** 동작하는 AI 회의록 프로그램.
음성 인식(STT), 화자 분리, 번역, AI 요약을 오픈소스 모델로 구성한다.

> 현재 상태: **MVP** — 녹음(실시간 자막·번역) / 업로드 → 정밀 음성 인식 → 화자 분리 → 번역 → 녹취록 편집 → (선택) AI 요약 → Markdown 내보내기.

## 실행

`run.bat` 더블클릭 → 브라우저에서 http://localhost:8000 이 열린다. (처음 실행 시 자동 설치)

| 기능 | 사용법 |
|---|---|
| 녹음 + 실시간 자막 | "녹음 시작" → 말하면 자막 표시 (말을 잠시 멈추면 문장 확정) → "녹음 종료" 하면 정밀 분석 자동 시작 |
| 파일 업로드 | m4a·mp3·wav·mp4 등 |
| 참석자 수 | 알면 지정하는 편이 화자 분리가 정확함 |
| 음성 언어 | "한국어" 또는 "자동 감지(다국어)" — 외국인과 대화할 때 자동 감지 |
| 번역 | 새 회의에서 번역 언어를 고르면 실시간 자막 아래와 최종 녹취록에 번역 표시. 저장된 회의는 상단 "번역" 버튼으로 다른 언어로도 번역 (NLLB-200, CPU, 30개 언어) |
| 양방향 번역 | 번역에서 "한국어↔영어" 등 선택 + 음성 언어 "자동 감지" → 한국어 발언은 외국어로, 외국어 발언은 한국어로 자막 번역 |
| 화자 이름 | 참석자 칸에서 "화자 1" → 실제 이름 |
| 녹취록 수정 | 문장을 클릭해 바로 수정, 시간을 클릭하면 그 위치부터 재생 |
| AI 요약 | [Ollama](https://ollama.com) 설치 후 `ollama pull qwen3:4b` |
| 휴대폰 | `run.bat --host 0.0.0.0` 후 Tailscale 주소로 접속 (휴대폰 녹음은 HTTPS 필요: `tailscale serve`) |

모델 위치: 음성 인식 모델은 `HF_HOME`(기본 `D:\huggingface`), 화자 분리 모델은 `MN_MODELS_DIR`(기본 `D:\models`).
화자 분리 모델 받기:

```bash
mkdir -p /d/models/diarization && cd /d/models/diarization
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 | tar xj
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

## 핵심 설계

- **2-pass 처리**: 회의 중에는 가벼운 모델로 빠른 자막(초안), 회의 후에는 고성능 모델로 원본 음성을 재분석해 최종 회의록 생성.
- **교체 가능한 엔진**: STT / 화자 분리 / 번역 / 요약을 인터페이스로 분리해 모델을 설정만으로 교체.
- **측정 우선**: CER·DER·지연시간을 자동 측정해 상용 서비스와 같은 음성으로 비교.
- **완전 로컬**: 음성·텍스트를 외부로 전송하지 않음.

자세한 내용: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/ROADMAP.md](docs/ROADMAP.md)

## 개발 환경

Python **3.11 또는 3.12** 사용 (3.13+는 PyTorch/CTranslate2 호환 문제 가능).

```powershell
# uv 설치 (권장)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

uv sync --extra cuda         # NVIDIA GPU 사용 시
uv run pytest                # 테스트
```

uv 없이:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,cuda]"
pytest
```

## 실시간 자막 지연 측정

```powershell
# 서버 실행 중일 때, 녹음 파일을 실제 속도로 흘려보내 자막 지연을 측정
python -m bench.live_sim "bench/data/meeting01.m4a"
```

## STT 벤치마크 (0단계)

```powershell
# bench/data/ 에 음성(.wav/.mp3/.m4a)과 같은 이름의 정답 텍스트(.txt)를 둔다
uv run python -m bench.stt_bench --models small large-v3-turbo --device auto
```

결과는 `bench/results/` 에 CSV로 저장된다. 자세한 사용법: [bench/README.md](bench/README.md)

## 디렉터리 구조

```
src/meeting_notes/
  server.py          # FastAPI 웹 서버 / API
  pipeline.py        # 회의 후 처리: 음성 인식 → 화자 분리 → 정렬 → 저장
  align.py           # 단어 단위 화자 배정
  db.py              # SQLite
  config.py          # 설정 (MN_* 환경변수)
  engines/           # base(인터페이스), whisper_stt, sherpa_diarizer, ollama_summarizer
  eval/metrics.py    # CER 등 평가 지표
  web/               # 화면 (HTML/JS/CSS)
bench/               # 성능 측정 스크립트, 테스트 음성(커밋 제외)
docs/                # 설계 문서, 로드맵, ADR
tests/
```

## 라이선스 유의

사용하는 모델별 라이선스가 다르다 (예: NLLB-200은 비상업 용도 한정, pyannote 모델은 Hugging Face 약관 동의 필요).
개인 용도 기준으로 설계했으며 상업적 이용 시 각 모델 라이선스를 확인할 것.
