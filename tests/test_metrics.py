from meeting_notes.eval import cer, normalize_ko


def test_normalize_drops_space_and_punct():
    assert normalize_ko("안녕하세요, 회의 시작합니다!") == "안녕하세요회의시작합니다"


def test_cer_identical_ignores_spacing():
    assert cer("다음 주 월요일에 검토", "다음주 월요일에 검토.") == 0.0


def test_cer_one_substitution():
    # ref normalized: "보고서작성" (5 chars), one substitution
    assert cer("보고서 작성", "보고서 작상") == 1 / 5


def test_cer_insertion_and_deletion():
    assert cer("abc", "abxc") == 1 / 3
    assert cer("abc", "ac") == 1 / 3


def test_cer_empty_reference():
    assert cer("", "") == 0.0
    assert cer("", "abc") == 1.0
