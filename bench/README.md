# 벤치마크

## 테스트 음성 준비

`bench/data/` 에 음성 파일과 **같은 이름의 정답 텍스트**를 둔다. (이 폴더는 git에 커밋되지 않음)

```
bench/data/
  meeting01.m4a
  meeting01.txt     # 사람이 직접 받아 적은 정답 (띄어쓰기·문장부호는 채점에서 무시)
  meeting02.wav
  meeting02.txt
```

권장 구성 (5~10개, 각 2~5분):

- 조용한 회의실 / 소음 있는 환경
- 2명 / 3명 이상
- 전문용어가 많은 대화
- 휴대폰 녹음 / PC 마이크 녹음
- (선택) 외국어 섞인 대화

정답 텍스트가 없으면 오류율(CER) 없이 속도만 측정하고, 인식 결과는 `bench/results/transcripts/`에 저장된다.
이 결과를 고쳐서 정답 텍스트로 쓰면 편하다.

## STT 벤치마크 실행

```powershell
uv sync --extra stt --extra cuda      # NVIDIA GPU 사용 시 cuda 포함
$env:HF_HOME = "D:\huggingface"        # (선택) 모델 저장 위치. large-v3는 약 3GB
uv run python -m bench.stt_bench --models small large-v3-turbo large-v3 --device auto
```

옵션:

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--models` | `small large-v3-turbo` | faster-whisper 모델 이름 |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--compute-type` | `auto` | `int8`, `int8_float16`, `float16` 등 |
| `--no-vad` | — | VAD 필터 끄기 (비교용) |
| `--prompt` | — | 용어 사전 텍스트 파일 (initial_prompt) |

결과: `bench/results/stt_YYYYMMDD_HHMMSS.csv`

| 열 | 의미 |
|---|---|
| `cer` | 문자 오류율 (낮을수록 좋음) |
| `rtf` | 처리시간 ÷ 음성길이 (1 미만 = 실시간보다 빠름) |
| `load_s` | 모델 로드 시간 |

## 상용 서비스 비교

같은 음성을 Tiro·CLOVA Note에 넣고 결과 텍스트를 `bench/data/<이름>.tiro.txt`, `<이름>.clova.txt` 로 저장하면
벤치마크가 함께 CER을 계산해 CSV에 넣는다.
