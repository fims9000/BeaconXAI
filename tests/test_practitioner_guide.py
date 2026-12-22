from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_practitioner_guide_exists_and_preserves_honest_limits():
    p = ROOT / "docs/beacon_2026/practitioner_guide_ru.md"
    text = p.read_text()
    assert "model-relative" in text.lower() or "относительно модели" in text.lower()
    assert "criterion 2 FAIL" in text
    assert "0/24" in text
    assert "не превзошёл k=2" in text
    assert "Нет человеческой оценки" in text or "человеческая оценка" in text.lower()
    readme = (ROOT / "docs/beacon_2026/README.md").read_text()
    assert "practitioner_guide_ru.md" in readme
