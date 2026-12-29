"""Unit tests for the structured Input Understanding & Parsing Layer."""

from app.core.schemas import Citation, SourceType
from app.orchestrator.chat_pipeline import build_structured_user_prompt
from app.services.input_parser import parse_user_input


def test_parse_user_input_extracts_article_numbers_and_normalizes_arabic_digits() -> None:
    parsed = parse_user_input("ممكن تشرحلي المادة (٥٣) والمادة ٤٥ مكرر من الدستور؟")
    assert parsed.article_numbers == ["53", "45 مكرر"]
    assert "دستور جمهورية مصر العربية 2014" in parsed.detected_laws
    assert parsed.needs_multidoc is True
    assert parsed.intent == "article_lookup"


def test_parse_user_input_detects_penalty_and_colloquial_law_alias() -> None:
    parsed = parse_user_input("لو صاحب الشغل فصلوني تعسفي إيه العقوبة والغرامة؟")
    assert parsed.intent == "penalty_inquiry"
    assert "قانون العمل المصري" in parsed.detected_laws
    assert parsed.prompt_directive != ""
    assert "قانون العمل المصري" in parsed.retrieval_hint


def test_parse_user_input_extracts_durations_and_monetary_amounts() -> None:
    parsed = parse_user_input("المهلة كام يوم لو الغرامة 5000 جنيه والتأخير 3 شهور؟")
    assert parsed.intent == "deadline_or_number"
    assert any("5000" in a and "جنيه" in a for a in parsed.monetary_amounts)
    assert any("3" in d and "شهور" in d for d in parsed.durations)


def test_parse_user_input_detects_comparison_and_followup() -> None:
    comp = parse_user_input("إيه الفرق بين المادة 10 والمادة 12 في قانون مجلس الدولة؟")
    assert comp.intent == "comparison"
    assert comp.needs_multidoc is True
    assert "قانون مجلس الدولة المصري" in comp.detected_laws

    followup = parse_user_input(
        "طب والعقوبة؟",
        history=[{"role": "user", "content": "اشرحلي المادة 315 عقوبات"}],
    )
    assert followup.is_followup is True
    assert followup.intent == "penalty_inquiry"


def test_parse_user_input_detects_procedure_contract_exception_and_case() -> None:
    assert parse_user_input("أعمل إيه عشان أرفع شكوى في العمل؟").intent == "procedure_steps"
    assert parse_user_input("راجعلي بند الشرط الجزائي في العقد").intent == "contract_review"
    assert parse_user_input("هل في استثناء في المادة دي؟").intent == "exception_inquiry"
    assert parse_user_input("إيه المبدأ اللي قالته محكمة النقض؟").intent == "case_ruling_inquiry"


def test_build_structured_user_prompt_injects_intent_directive() -> None:
    citation = Citation(
        source_type=SourceType.STATUTE,
        title="قانون العقوبات - مادة 315",
        text="يعاقب بالأشغال الشاقة المؤقتة كل من ارتكب سرقة...",
        score=0.92,
    )
    prompt = build_structured_user_prompt(
        query="ما العقوبة؟",
        citations=[citation],
        mode="legal_irac",
        intent_directive="ركّز على العقوبة الحرفية فقط.",
    )
    assert "توجيه خاص بنوع السؤال:" in prompt
    assert "ركّز على العقوبة الحرفية فقط." in prompt
