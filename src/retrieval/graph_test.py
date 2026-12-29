"""Tests for Neo4j graph construction and one-hop retrieval."""

from __future__ import annotations

from src.retrieval.graph import Neo4jGraphStore


class FakeResult:
    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def data(self) -> list[dict]:
        return self.records


class FakeSession:
    def __init__(self, seed_hits: list[dict], works: list[dict]) -> None:
        self.seed_hits = seed_hits
        self.works = works

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *_args: object) -> None:
        del _args
        return None

    def run(self, query: str, **_parameters: object) -> FakeResult:
        del _parameters
        if "fulltext.queryNodes" in query:
            return FakeResult(self.seed_hits)
        return FakeResult(self.works)


class FakeDriver:
    def __init__(self, seed_hits: list[dict], works: list[dict]) -> None:
        self.session_instance = FakeSession(seed_hits, works)

    def session(self) -> FakeSession:
        return self.session_instance


def test_search_terms_removes_special_characters_and_duplicate_terms() -> None:
    assert Neo4jGraphStore._search_terms(
        "GraphRAG: graphs & graph retrieval!"
    ) == ("graphrag graphs graph retrieval")


def test_search_terms_keeps_question_words_and_original_word_forms() -> None:
    assert Neo4jGraphStore._search_terms(
        "Which work systematically compares RAG with GraphRAG?"
    ) == "which work systematically compares rag with graphrag"


def test_search_terms_returns_empty_for_punctuation() -> None:
    assert Neo4jGraphStore._search_terms("?? -- :") == ""


def test_retrieve_preserves_graph_score_order_without_title_boost() -> None:
    graph = Neo4jGraphStore(
        FakeDriver(
            seed_hits=[{"id": "W1", "score": 1.0}],
            works=[
                {
                    "id": "W2",
                    "title": "Promises and Challenges with RAG and GraphRAG",
                    "score": 10.0,
                },
                {
                    "id": "W1",
                    "title": "RAG vs. GraphRAG: A Systematic Evaluation",
                    "score": 1.0,
                },
            ],
        )
    )

    results = graph.retrieve(
        "Which work systematically compares RAG with GraphRAG?", top_k=2
    )

    assert [work_id for work_id, _, _ in results] == ["W2", "W1"]
    assert [score for _, score, _ in results] == [10.0, 1.0]
