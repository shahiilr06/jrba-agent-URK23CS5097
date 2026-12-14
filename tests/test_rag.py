import rag


def test_tokenize_and_stopword_removal():
    assert rag.tokenize("What is the price of Millet Meals?") == ["price", "millet", "meals"]
    assert rag.tokenize("Is 641041 serviceable?!") == ["641041", "serviceable"]
    assert rag.tokenize("What is it for?") == []


def test_load_chunks_sorted_and_skips_headings(tmp_path):
    (tmp_path / "b.md").write_text("# Heading B\n\nFirst B.\n\nSecond B.\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("# Heading A\n\nOnly A.\n", encoding="utf-8")

    chunks = rag.load_chunks(str(tmp_path))
    assert [c["id"] for c in chunks] == ["a.md#1", "b.md#1", "b.md#2"]
    assert chunks[0]["source"] == "a.md"
    assert chunks[0]["text"] == "Only A."


def test_policy_search_ranking_ties_and_zero_scores(tmp_path):
    (tmp_path / "z.md").write_text("Millet meals cost 160.\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("Millet meals cost 160.\n", encoding="utf-8")

    ps = rag.PolicySearch(str(tmp_path))
    results = ps.search("millet", k=2)
    assert [r["id"] for r in results] == ["a.md#1", "z.md#1"]
    assert results[0]["score"] == results[1]["score"] > 0
    assert ps.search("biryani") == []


def test_rag_main_missing_question_uses_stderr(capsys):
    code = rag.main([])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "Usage:" in captured.err
