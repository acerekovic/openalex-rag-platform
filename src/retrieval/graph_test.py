from src.retrieval.graph import Neo4jGraphStore


def test_search_terms_removes_special_characters_and_duplicate_terms() -> None:
    assert Neo4jGraphStore._search_terms("GraphRAG: graphs & graph retrieval!") == (
        "graphrag graphs graph retrieval"
    )


def test_search_terms_returns_empty_for_punctuation() -> None:
    assert Neo4jGraphStore._search_terms("?? -- :") == ""
