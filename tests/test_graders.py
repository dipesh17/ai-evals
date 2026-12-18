from evals import graders


def test_exact_match_normalizes_case_and_period():
    assert graders.exact_match(" paris. ", {"expected": "Paris"}).passed


def test_contains_partial_credit():
    g = graders.contains("Tokyo and Lima", {"expected": ["Tokyo", "Nairobi", "Lima"]})
    assert not g.passed and abs(g.score - 2 / 3) < 1e-9


def test_numeric_uses_last_number():
    assert graders.numeric("3*12=36, 36-7 = 29", {"expected": 29}).passed
    assert graders.numeric("Total: $1,234.50", {"expected": 1234.5, "tolerance": 0.01}).passed
    assert not graders.numeric("no idea", {"expected": 1}).passed


def test_regex():
    assert graders.regex("2026-12-18", {"pattern": r"^\s*2026-12-18\s*$"}).passed
