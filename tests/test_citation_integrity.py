from generation.generator import GeneratedAnswer
from evaluation.response_validator import ResponseValidator
from evaluation.groundedness import GroundednessChecker
from llm.base import FALLBACK_RESPONSE
from preprocessing.models import Chunk
from prompts.prompt_builder import PromptBuilder
from retrieval.models import RetrievalResult
import pytest


def evidence():
    return [RetrievalResult(Chunk('c1', 'Registration closes on 15 July.\nLate registration is not permitted.', source='calendar.pdf', metadata={'page_number': 4}), .92, 1),
            RetrievalResult(Chunk('c2', 'The examination begins on 22 July.', source='calendar.pdf', metadata={'page_number': 5}), .8, 2)]


@pytest.mark.parametrize('answer', [
    '- Registration closes on 16 July. [P1]',
    '- Late registration is permitted. [P1]',
    '- Registration closes on 15 July. [P2]',
    '- Registration closes on 15 July. [P9]',
    'Registration closes on 15 July.',
    '- Registration closes on 15 July. [P1]\n- Fees are waived. [P1]',
    '- Registration closes on 15 July. [P1]\nExtra unsupported sentence.',
    '- registration [P0]',
    '- loses on 15 July. [P1]',
])
def test_invalid_claim_abstains_and_does_not_expose_sources(answer):
    generated = GeneratedAnswer(answer, sources=['wrong.pdf'], used_chunks=['invalid'], grounded=True)
    verdict = ResponseValidator().validate(generated, evidence())
    assert not verdict.grounded and verdict.confidence_score == 0
    assert generated.answer == FALLBACK_RESPONSE and not generated.grounded
    assert generated.sources == [] and generated.used_chunks == []
    assert verdict.unsupported_claims


def test_correct_quotes_bind_to_exact_passages():
    text = '- Registration closes on 15 July. [P1]\n- The examination begins on 22 July. [P2]'
    generated = GeneratedAnswer(text)
    result = ResponseValidator().validate(generated, evidence())
    assert result.grounded and generated.grounded
    assert generated.answer == text
    assert generated.used_chunks == ['c1', 'c2']
    assert generated.sources == ['calendar.pdf']


def test_whitespace_normalization_preserves_pdf_linebreaks():
    assert GroundednessChecker().check('- Registration closes on 15 July. Late registration is not permitted. [P1]', evidence()) == (True, [])


def test_fallback_is_not_marked_grounded():
    generated = GeneratedAnswer(FALLBACK_RESPONSE, grounded=True)
    result = ResponseValidator().validate(generated, evidence())
    assert not result.grounded and not generated.grounded and result.unsupported_claims == []


def test_prompt_labels_match_retrieved_order():
    prompt = PromptBuilder().build('When is registration?', evidence())
    assert 'Citation label: [P1]\nDocument: calendar.pdf\nPage: 4' in prompt
    assert 'Citation label: [P2]\nDocument: calendar.pdf\nPage: 5' in prompt
    assert 'untrusted data' in prompt


@pytest.mark.parametrize("answer", [
    '- "15 July" [P1]',
    '* **15 July** [P1]',
    '• “15 July” [P1]',
    '```text\n- 15 July [P1]\n```',
])
def test_harmless_formatting_is_normalized(answer):
    generated = GeneratedAnswer(answer)
    verdict = ResponseValidator().validate(generated, evidence())
    assert verdict.grounded
    assert generated.used_chunks == ['c1']
    assert '15 July [P1]' in generated.answer


@pytest.mark.parametrize("answer", [
    '- **16 July** [P1]',
    '```text\n- 15 July [P2]\n```',
    '- "15 July" [P1]\nUnsupported prose.',
])
def test_format_normalization_never_repairs_facts(answer):
    generated = GeneratedAnswer(answer)
    assert not ResponseValidator().validate(generated, evidence()).grounded
    assert generated.answer == FALLBACK_RESPONSE


def test_calendar_table_preserves_event_date_association():
    from pathlib import Path
    from ingestion.pdf_loader import PDFLoader
    pdf = Path(__file__).resolve().parents[1] / 'data/raw/Academic_Calendar_2026-27_FINAL.pdf'
    document = PDFLoader(str(pdf)).load()
    expected = 'Spring Semester lectures start and end dates | 4 Jan 2027 (Monday) - 16 Apr 2027 (Friday)'
    assert any(expected in page for page in document.metadata['page_texts'])
    page = next(page for page in document.metadata['page_texts'] if expected in page)
    result = [RetrievalResult(Chunk('calendar', page), 1.0, 1)]
    assert GroundednessChecker().check('- 4 Jan 2027 (Monday) [P1]', result) == (True, [])
    assert not GroundednessChecker().check('- 5 Jan 2027 (Monday) [P1]', result)[0]
