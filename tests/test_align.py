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
