# Meeting Notes — 로컬 AI 회의록

외부 서버·유료 API 없이 **내 PC에서** 동작하는 AI 회의록 프로그램.
음성 인식(STT), 화자 분리, 번역, AI 요약을 오픈소스 모델로 구성한다.

> 현재 상태: **0단계 (기반·측정)** — 프로젝트 뼈대와 성능 측정 도구만 있음.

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

uv sync                      # 기본 의존성
uv sync --extra stt          # faster-whisper 포함 (벤치마크용)
uv run pytest                # 테스트
```

uv 없이:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,stt]"
pytest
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
  config.py          # 설정 (모델 이름, 장치 등)
  engines/base.py    # STT / Diarizer / Translator / Summarizer 인터페이스
  eval/metrics.py    # CER 등 평가 지표
bench/               # 성능 측정 스크립트, 테스트 음성(커밋 제외)
docs/                # 설계 문서, 로드맵, ADR
tests/
```

## 라이선스 유의

사용하는 모델별 라이선스가 다르다 (예: NLLB-200은 비상업 용도 한정, pyannote 모델은 Hugging Face 약관 동의 필요).
개인 용도 기준으로 설계했으며 상업적 이용 시 각 모델 라이선스를 확인할 것.
