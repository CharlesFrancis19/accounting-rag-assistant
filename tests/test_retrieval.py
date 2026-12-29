"""Tests that retrieval finds the right document for a question."""


def test_gst_question_retrieves_gst_document(assistant):
    results = assistant.retrieve("What is the GST rate in New Zealand?", k=4)
    docs = [chunk.document for _score, chunk in results]
    assert "01-gst-basics.md" in docs
    assert results[0][1].document == "01-gst-basics.md"


def test_paye_question_retrieves_payroll_document(assistant):
    results = assistant.retrieve(
        "What is PAYE and how much KiwiSaver must an employer contribute?",
        k=4,
    )
    docs = [chunk.document for _score, chunk in results]
    assert "06-payroll-and-paye.md" in docs


def test_depreciation_question_retrieves_depreciation_document(assistant):
    results = assistant.retrieve(
        "How does straight-line depreciation work?", k=4
    )
    docs = [chunk.document for _score, chunk in results]
    assert "05-depreciation-basics.md" in docs


def test_retrieval_scores_are_ordered(assistant):
    results = assistant.retrieve("How does bank reconciliation work?", k=4)
    scores = [score for score, _chunk in results]
    assert scores == sorted(scores, reverse=True)
    assert len(results) == 4
