from meeting_notes.align import assign_speakers, speaker_at
from meeting_notes.engines.base import SpeakerTurn, Transcript, TranscriptSegment, Word
from meeting_notes.engines.sherpa_diarizer import drop_minor_speakers, relabel

TURNS = [SpeakerTurn(0, 5, "A"), SpeakerTurn(5, 10, "B")]


def test_speaker_at_max_overlap_and_nearest():
    assert speaker_at(3, 6, TURNS) == "A"
    assert speaker_at(4.5, 7, TURNS) == "B"
    assert speaker_at(12, 13, TURNS) == "B"  # no overlap → nearest
    assert speaker_at(0, 1, []) == "SPEAKER_00"


def test_assign_splits_segment_at_speaker_change():
    seg = TranscriptSegment(
        3, 8, "안녕하세요 반갑습니다",
        words=[Word(3, 4, " 안녕하세요"), Word(6, 7, " 반갑습니다")],
    )
    out = assign_speakers(Transcript([seg]), TURNS)
    assert [(u.speaker, u.text) for u in out] == [("A", "안녕하세요"), ("B", "반갑습니다")]


def test_assign_merges_same_speaker_across_segments():
    segs = [
        TranscriptSegment(0, 2, "첫 문장", words=[Word(0, 2, " 첫 문장")]),
        TranscriptSegment(2.5, 4, "둘째 문장", words=[Word(2.5, 4, " 둘째 문장")]),
    ]
    out = assign_speakers(Transcript(segs), TURNS)
    assert len(out) == 1 and out[0].text == "첫 문장 둘째 문장" and out[0].end == 4


def test_drop_minor_speakers_and_relabel():
    turns = [(0, 10, 5), (10, 11, 9), (11, 20, 7)]
    fixed = drop_minor_speakers(turns)
    assert [t[2] for t in fixed] == [5, 5, 7]
    assert [t.speaker for t in relabel(fixed)] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]


def test_guess_lang():
    from meeting_notes.engines.nllb_translator import guess_lang

    assert guess_lang("안녕하세요 report") == "ko"
    assert guess_lang("会議は午後3時に始まります") == "ja"
    assert guess_lang("会议将于下午三点开始") == "zh"
    assert guess_lang("Hello everyone", "ko") == "en"
    assert guess_lang("Hola a todos", "es") == "es"
    assert guess_lang("12:30", "ko") == "ko"


def test_split_sentences():
    from meeting_notes.engines.nllb_translator import split_sentences

    assert split_sentences("안녕하세요. 반갑습니다! 네?") == ["안녕하세요.", "반갑습니다!", "네?"]
    assert split_sentences("会議です。始めます。") == ["会議です。", "始めます。"]
    assert split_sentences("no end") == ["no end"]


def test_assign_keeps_languages_apart():
    segs = [
        TranscriptSegment(0, 2, "Hello", words=[Word(0, 2, " Hello")], language="en"),
        TranscriptSegment(2.2, 4, "안녕하세요", words=[Word(2.2, 4, " 안녕하세요")], language="ko"),
    ]
    out = assign_speakers(Transcript(segs), [SpeakerTurn(0, 10, "A")])
    assert [(u.text, u.language) for u in out] == [("Hello", "en"), ("안녕하세요", "ko")]


def test_translation_targets():
    from meeting_notes.engines.nllb_translator import is_valid_target, target_for

    assert target_for("ko", "en") == "en"
    assert target_for("en", "en") is None
    assert target_for("ko", "ko<>en") == "en"
    assert target_for("en", "ko<>en") == "ko"
    assert target_for("vi", "ko<>en") == "ko"
    assert is_valid_target("ko<>vi") and is_valid_target("en")
    assert not is_valid_target("ko<>ko") and not is_valid_target("xx") and not is_valid_target("ko<>")
