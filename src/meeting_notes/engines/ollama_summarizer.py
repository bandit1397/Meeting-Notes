"""Meeting summary via a local Ollama server (optional)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

DEFAULT_TEMPLATE = """다음은 회의 녹취록이다. 한국어로 회의록을 Markdown 형식으로 작성하라.
녹취록에 없는 내용은 지어내지 말 것.

## 회의 주제
## 주요 논의 내용
(화자별 핵심 발언 요약, 글머리표)
## 결정 사항
## 할 일
(- [ ] 담당자: 할 일 (기한) — 담당자나 기한이 없으면 생략)

녹취록:
{transcript}
"""


class OllamaUnavailable(RuntimeError):
    pass


class OllamaSummarizer:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", timeout: float = 900):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def summarize_text(self, transcript: str, template: str = DEFAULT_TEMPLATE) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": template.format(transcript=transcript),
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2, "num_ctx": 8192},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.url}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = json.loads(r.read())["response"]
        except (urllib.error.URLError, OSError) as e:
            raise OllamaUnavailable(str(e)) from e
        # Some models still emit a reasoning block
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
