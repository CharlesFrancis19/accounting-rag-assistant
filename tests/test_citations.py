"""Tests that answers come with source citations."""


def test_answer_includes_sources(assistant):
    result = assistant.ask("What is the GST rate in New Zealand?")
    assert result["sources"], "expected at least one source"
    for source in result["sources"]:
        assert source["document"].endswith(".md")
        assert isinstance(source["chunk"], int)
        assert source["text"]


def test_answer_text_cites_documents(assistant):
    result = assistant.ask("What is the GST rate in New Zealand?")
    assert "01-gst-basics.md" in result["answer"]
    assert "15%" in result["answer"]


def test_answer_cites_payroll_document(assistant):
    result = assistant.ask("When must employers file payday filing?")
    cited = [s["document"] for s in result["sources"]]
    assert "06-payroll-and-paye.md" in cited
