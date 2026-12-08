# 아키텍처

## 목표

| 목표 | 기준 |
|---|---|
| 최종 회의록 품질 | 같은 음성 기준 상용 서비스(Tiro, CLOVA Note)와 CER 비교 시 근접 |
| 실시간 자막 지연 | 발화 종료 후 3초 이내 (하드웨어에 따라 조정) |
| 비용 | 유료 API·외부 서버 0원 |
| 개인정보 | 음성·텍스트 외부 전송 없음 |

## 핵심 원칙

### 1. 2-pass 처리

```
               ┌─ 회의 중 (속도 우선) ───────────────────────┐
음성 입력 ─────┤  VAD → 경량 STT(small/turbo) → 실시간 자막   │
   │           │              └→ 번역(선택)                  │
   │           └─────────────────────────────────────────────┘
   ▼ 원본 음성 저장
               ┌─ 회의 후 (정확도 우선, 작업 큐) ────────────┐
               │  VAD → STT large-v3 재인식                  │
               │  → 화자 분리(pyannote) → 단어-화자 정렬     │
               │  → LLM 교정 · 요약 · 결정사항 · 할 일       │
               └─────────────────────────────────────────────┘
```

실시간 자막은 "초안"이며 최종 품질은 회의 후 처리가 결정한다.
따라서 PC 성능이 낮아도 최종 결과 품질은 유지되고, 처리 시간만 늘어난다.

### 2. 교체 가능한 엔진

모든 AI 구성요소는 `src/meeting_notes/engines/base.py`의 인터페이스를 구현한다.
더 나은 모델이 나오면 구현체 추가 + 설정 변경만으로 교체한다.

| 인터페이스 | 기본 구현 | 대안 |
|---|---|---|
| `VAD` | Silero VAD | — |
| `STTEngine` | faster-whisper (large-v3 / large-v3-turbo) | 한국어 파인튜닝 Whisper |
| `Diarizer` | pyannote community-1 | NVIDIA Streaming Sortformer (실시간, GPU) |
| `Translator` | NLLB-200 distilled 600M (CTranslate2 int8, CPU) | NLLB 1.3B (`MN_TRANSLATION_MODEL`), LLM 번역 |
| `Summarizer` | Ollama + Qwen3 (4B / 8B) | 사용자 선택 시 외부 LLM |
| `TTSEngine` | (사용 안 함 — 음성 출력 기능 제외) | — |

### 3. 실시간 인식 방식

토큰 단위 스트리밍 대신 **발화 단위 확정**으로 시작한다.
VAD가 침묵(예: 500ms)을 감지하면 그 구간을 STT로 보내 확정 자막으로 표시한다.
저사양 PC에서 안정적이며, 이후 필요하면 LocalAgreement 방식 스트리밍(whisper_streaming)으로 확장한다.

### 4. 정확도 향상 기법

- **VAD 선적용**: 침묵 구간 제거로 Whisper 환각(hallucination) 억제
- `condition_on_previous_text=False`: 반복·환각 전파 방지
- **용어 사전**: 업무 전문용어를 `initial_prompt` / hotwords로 주입
- **LLM 후교정**: 맞춤법·고유명사 교정 (원문은 별도 보존)

## 시스템 구성

```
[휴대폰 브라우저 (PWA)] ─WebSocket─┐
[PC 마이크 + 시스템 소리 (WASAPI loopback)] ─┤  Tailscale (tailscale serve → HTTPS)
                                    ▼
                    FastAPI 서버 (로컬 PC)
                    ├─ 실시간 파이프라인 (WebSocket)
                    ├─ 작업 큐 (회의 후 처리)
                    ├─ REST API
                    └─ MCP 서버 (Claude 등에서 회의록 질의)
                                    ▼
          SQLite (+FTS5 전문검색) · 원본 음성 (Opus) · 내보내기 (MD / DOCX / PDF)
```

- 휴대폰 브라우저는 **HTTPS에서만 마이크 사용 가능** → `tailscale serve`로 인증서 해결.
- 회의 후 처리는 GPU 메모리를 순차 사용 (STT → 화자 분리 → LLM, 모델을 단계별로 로드·해제).

## 데이터 모델 (초안)

```
meeting(id, title, started_at, duration_s, audio_path, status)
speaker(id, meeting_id, label, display_name)
segment(id, meeting_id, speaker_id, start_s, end_s, text, text_corrected, lang, pass)  -- pass: live | final
translation(segment_id, lang, text)
summary(meeting_id, template, content_md, created_at)
action_item(id, meeting_id, owner, task, due)
```

## 평가 체계

`bench/`에서 다음을 자동 측정한다.

| 지표 | 대상 | 설명 |
|---|---|---|
| CER | STT | 한국어는 띄어쓰기 영향이 큰 WER 대신 문자 오류율 사용 (공백·문장부호 제거 후) |
| DER | 화자 분리 | pyannote.metrics |
| RTF | 전체 | 처리시간 / 음성길이 (1 미만이면 실시간보다 빠름) |
| 지연 | 실시간 | 발화 종료 → 자막 표시 시간 |

같은 테스트 음성을 Tiro·CLOVA Note에도 넣어 결과를 비교표로 기록한다.

## 하드웨어 고려

| 구성 | 회의 후 처리 | 실시간 자막 | 실시간 통역 |
|---|---|---|---|
| GPU 2GB급 / RAM 8GB | 가능 (느림) | small 모델 수준 | 어려움 |
| RTX 3060 12GB / RAM 32GB | 양호 | turbo 가능 | 조건부 가능 |
| VRAM 24GB급 | 우수 | 우수 | 양호 |

업그레이드 여부는 0단계 벤치마크 결과로 결정한다.

## 보안

- 기본값은 완전 로컬. 외부 LLM 연동은 명시적으로 켤 때만 사용.
- 녹음 데이터는 저장소에 커밋하지 않음 (`.gitignore`).
- 업무 적용 전 소속 기관의 보안·개인정보 규정 확인 필요.
