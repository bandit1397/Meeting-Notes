"""Machine translation with NLLB-200 (CTranslate2 int8). Runs on CPU by default.

License note: NLLB-200 weights are CC-BY-NC-4.0 (non-commercial).
"""

from __future__ import annotations

import os
import re
import threading

# Whisper language code → NLLB-200 code (languages most likely in Korean workplaces)
NLLB_CODES = {
    "ko": "kor_Hang", "en": "eng_Latn", "ja": "jpn_Jpan", "zh": "zho_Hans",
    "vi": "vie_Latn", "th": "tha_Thai", "ru": "rus_Cyrl", "es": "spa_Latn",
    "fr": "fra_Latn", "de": "deu_Latn", "id": "ind_Latn", "tl": "tgl_Latn",
    "uz": "uzn_Latn", "mn": "khk_Cyrl", "ne": "npi_Deva", "km": "khm_Khmr",
    "ar": "arb_Arab", "hi": "hin_Deva", "pt": "por_Latn", "it": "ita_Latn",
    "ms": "zsm_Latn", "my": "mya_Mymr", "kk": "kaz_Cyrl", "uk": "ukr_Cyrl",
    "bn": "ben_Beng", "si": "sin_Sinh", "ur": "urd_Arab", "fa": "pes_Arab",
    "tr": "tur_Latn", "lo": "lao_Laoo",
}

_HANGUL = re.compile(r"[가-힣]")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[一-鿿]")
_CYRILLIC = re.compile(r"[Ѐ-ӿ]")
_THAI = re.compile(r"[฀-๿]")


def guess_lang(text: str, default: str | None = None) -> str | None:
    """Cheap script-based language guess for a transcript line (whisper code)."""
    if _HANGUL.search(text):
        return "ko"
    if _KANA.search(text):
        return "ja"
    if _HAN.search(text):
        return "zh"
    if _THAI.search(text):
        return "th"
    if _CYRILLIC.search(text):
        return default if default in ("ru", "uk", "mn", "kk") else "ru"
    if re.search(r"[A-Za-z]", text):
        # Latin script: trust whisper's detection if it was a Latin-script language
        return default if default and default not in ("ko", "ja", "zh", "th") else "en"
    return default


def target_for(source: str | None, translate_to: str) -> str | None:
    """Resolve the target language. translate_to is a language ("en") or a two-way pair
    ("ko<>en": Korean speech → English, any other language → Korean). None = no translation."""
    if "<>" in translate_to:
        home, other = translate_to.split("<>", 1)
        target = other if source == home else home
    else:
        target = translate_to
    return None if not target or target == source else target


def is_valid_target(translate_to: str) -> bool:
    parts = translate_to.split("<>") if "<>" in translate_to else [translate_to]
    return len(parts) in (1, 2) and all(p in NLLB_CODES for p in parts) and len(set(parts)) == len(parts)


_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|(?<=[。！？])")
_NO_SPACE_LANGS = {"ja", "zh", "th", "lo", "km", "my"}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


class NllbTranslator:
    def __init__(self, repo: str, device: str = "cpu", threads: int | None = None):
        self.repo = repo
        self.device = device
        self.threads = threads or max(1, (os.cpu_count() or 2) - 1)
        self._translator = None
        self._tok = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        with self._lock:
            if self._translator is not None:
                return
            import ctranslate2
            from huggingface_hub import snapshot_download
            from tokenizers import Tokenizer

            path = self.repo
            if not os.path.isdir(path):
                path = snapshot_download(self.repo, allow_patterns=["*.json", "*.bin", "*.txt"])
            self._tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
            self._translator = ctranslate2.Translator(
                path, device=self.device, compute_type="int8", intra_threads=self.threads
            )

    def translate(self, texts: list[str], source_lang: str, target_lang: str) -> list[str]:
        """Translate texts. Languages are whisper codes (ko, en, ...).

        NLLB tends to drop content from long multi-sentence inputs, so each text is
        split into sentences, translated as one batch, and joined back."""
        if not texts:
            return []
        pieces: list[str] = []
        spans: list[tuple[int, int]] = []
        for t in texts:
            sents = split_sentences(t) or [t]
            spans.append((len(pieces), len(pieces) + len(sents)))
            pieces.extend(sents)
        out = self._translate_raw(pieces, source_lang, target_lang)
        joiner = "" if target_lang in _NO_SPACE_LANGS else " "
        return [joiner.join(out[a:b]).strip() for a, b in spans]

    def _translate_raw(self, texts: list[str], source_lang: str, target_lang: str) -> list[str]:
        if not texts:
            return []
        src, tgt = NLLB_CODES.get(source_lang), NLLB_CODES.get(target_lang)
        if not src or not tgt:
            raise ValueError(f"unsupported language: {source_lang} → {target_lang}")
        if src == tgt:
            return list(texts)
        self._load()
        assert self._tok is not None and self._translator is not None
        batch = [[src, *self._tok.encode(t, add_special_tokens=False).tokens, "</s>"] for t in texts]
        results = self._translator.translate_batch(
            batch,
            target_prefix=[[tgt]] * len(batch),
            beam_size=2,
            max_batch_size=16,
            max_decoding_length=256,
            repetition_penalty=1.1,
        )
        out = []
        for r in results:
            ids = [self._tok.token_to_id(t) for t in r.hypotheses[0][1:]]
            out.append(self._tok.decode([i for i in ids if i is not None], skip_special_tokens=True).strip())
        return out
