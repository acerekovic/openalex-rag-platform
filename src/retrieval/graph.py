"""Build and query the OpenAlex knowledge graph in Neo4j."""

from __future__ import annotations

import re
from typing import Any

from neo4j.exceptions import Neo4jError, ServiceUnavailable

from src.processing.documents import prepare_work


class GraphRetrievalUnavailableError(RuntimeError):
    """Raised when Neo4j cannot serve a graph retrieval request."""


class Neo4jGraphStore:
    """Loads an OpenAlex knowledge graph and retrieves works through links."""

    INDEX_NAME = "openalex_work_text"

    def __init__(self, driver: Any) -> None:
        """Initializes the graph store with an existing Neo4j driver.

        Args:
            driver: Neo4j driver used for sessions and transactions.
        """
        self.driver = driver

    @classmethod
    def connect(
        cls,
        uri: str,
        username: str,
        password: str,
    ) -> Neo4jGraphStore:
        """Connects to Neo4j and returns a graph store.

        Args:
            uri: Neo4j connection URI.
            username: Database username.
            password: Database password.

        Returns:
            Graph store backed by the connected Neo4j driver.

        Raises:
            ImportError: If the Neo4j driver package is unavailable.
        """
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise ImportError(
                "Install the neo4j package to use GraphRAG."
            ) from exc
        return cls(GraphDatabase.driver(uri, auth=(username, password)))

    def close(self) -> None:
        """Closes the underlying Neo4j driver."""
        self.driver.close()

    def ensure_schema(self) -> None:
        """Creates the graph constraints and indexes required for retrieval."""
        statements = (
            "CREATE CONSTRAINT work_id_unique IF NOT EXISTS "
            "FOR (w:Work) REQUIRE w.openalex_id IS UNIQUE",
            "CREATE INDEX author_id IF NOT EXISTS "
            "FOR (a:Author) ON (a.openalex_id)",
            "CREATE INDEX topic_id IF NOT EXISTS "
            "FOR (t:Topic) ON (t.openalex_id)",
            "CREATE FULLTEXT INDEX openalex_work_text IF NOT EXISTS "
            "FOR (w:Work) ON EACH [w.title, w.abstract]",
        )
        with self.driver.session() as session:
            for statement in statements:
                session.run(statement).consume()
            session.run("CALL db.awaitIndexes(30)").consume()

    @staticmethod
    def _write_batch(tx: Any, works: list[dict[str, Any]]) -> None:
        """Writes prepared works and their graph relationships in a transaction.

        Args:
            tx: Active Neo4j transaction.
            works: Prepared works to create or update.
        """
        tx.run(
            """
            UNWIND $works AS work
            MERGE (w:Work {openalex_id: work.openalex_id})
            WITH w, work
            OPTIONAL MATCH (w)-[r:AUTHORED_BY|HAS_TOPIC|CITES]->()
            WITH w, work, collect(r) AS old_relationships
            FOREACH (relationship IN old_relationships | DELETE relationship)
            SET w.title = work.title,
                w.abstract = work.abstract,
                w.publication_year = work.publication_year,
                w.publication_date = work.publication_date,
                w.cited_by_count = work.cited_by_count,
                w.source = work.source
            """,
            works=works,
        ).consume()
        tx.run(
            """
            UNWIND $works AS work
            MATCH (w:Work {openalex_id: work.openalex_id})
            UNWIND work.authors AS author
            MERGE (a:Author {openalex_id: author.id})
            SET a.name = author.name
            MERGE (w)-[:AUTHORED_BY]->(a)
            """,
            works=works,
        ).consume()
        tx.run(
            """
            UNWIND $works AS work
            MATCH (w:Work {openalex_id: work.openalex_id})
            UNWIND work.topics AS topic
            MERGE (t:Topic {openalex_id: topic.id})
            SET t.name = topic.name
            MERGE (w)-[:HAS_TOPIC]->(t)
            """,
            works=works,
        ).consume()
        tx.run(
            """
            UNWIND $works AS work
            MATCH (w:Work {openalex_id: work.openalex_id})
            UNWIND work.referenced_works AS reference_id
            MERGE (referenced:Work {openalex_id: reference_id})
            MERGE (w)-[:CITES]->(referenced)
            """,
            works=works,
        ).consume()

    def load_works(
        self, raw_works: list[dict[str, Any]], batch_size: int = 100
    ) -> int:
        """Prepare and load raw OpenAlex records.

        Args:
            raw_works: Raw OpenAlex work records.
            batch_size: Maximum number of works to write per transaction.

        Returns:
            Number of works loaded.
        """
        works = [prepare_work(work) for work in raw_works]
        return self.load_prepared_works(works, batch_size=batch_size)

    def load_prepared_works(
        self,
        works: list[dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        """Load records already prepared by the shared processing layer.

        Args:
            works: Prepared OpenAlex works.
            batch_size: Maximum number of works to write per transaction.

        Returns:
            Number of works loaded.

        Raises:
            ValueError: If ``batch_size`` is less than one.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.ensure_schema()
        with self.driver.session() as session:
            for start in range(0, len(works), batch_size):
                session.execute_write(
                    self._write_batch,
                    works[start : start + batch_size],
                )
        return len(works)

    @staticmethod
    def _search_terms(query: str) -> str:
        """Extracts unique alphanumeric search terms from a query.

        Args:
            query: User query text.

        Returns:
            Up to twelve unique lowercase terms joined by spaces.
        """
        terms = re.findall(r"[A-Za-z0-9]+", query.lower())
        return " ".join(dict.fromkeys(terms[:12]))

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Retrieves full-text seeds and their one-hop graph neighbors.

        Args:
            query: Text used to find full-text seed works.
            top_k: Maximum number of works to return.

        Returns:
            Work IDs, graph scores, and work metadata in score order.

        Raises:
            ValueError: If ``top_k`` is less than one.
            GraphRetrievalUnavailableError: If Neo4j cannot serve the query.
        """
        if top_k < 1:
            raise ValueError("top_k must be positive")
        search_terms = self._search_terms(query)
        if not search_terms:
            return []

        try:
            with self.driver.session() as session:
                seed_records = session.run(
                    """
                CALL db.index.fulltext.queryNodes($index_name, $search_query)
                YIELD node, score
                RETURN node.openalex_id AS id, score
                ORDER BY score DESC
                LIMIT $limit
                    """,
                    index_name=self.INDEX_NAME,
                    search_query=search_terms,
                    limit=top_k * 2,
                ).data()
                if not seed_records:
                    return []

                expanded = session.run(
                    """
                UNWIND $seed_hits AS hit
                MATCH (seed:Work {openalex_id: hit.id})
                OPTIONAL MATCH (seed)-[:CITES]-(cited:Work)
                OPTIONAL MATCH
                    (seed)-[:AUTHORED_BY|HAS_TOPIC]-(entity)
                          -[:AUTHORED_BY|HAS_TOPIC]-(related:Work)
                WITH hit, seed,
                     collect(DISTINCT cited) + collect(DISTINCT related)
                         AS neighbors
                UNWIND [seed] + neighbors AS candidate
                WITH hit, seed, candidate
                WHERE candidate IS NOT NULL
                WITH candidate,
                     max(CASE
                         WHEN candidate.openalex_id = seed.openalex_id
                         THEN hit.score
                         ELSE hit.score * 0.5
                     END) AS score
                OPTIONAL MATCH (candidate)-[:AUTHORED_BY]->(author:Author)
                RETURN candidate.openalex_id AS id,
                       candidate.title AS title,
                       candidate.abstract AS abstract,
                       candidate.publication_year AS publication_year,
                       candidate.cited_by_count AS cited_by_count,
                       candidate.source AS source,
                       collect(DISTINCT CASE WHEN author IS NULL THEN null
                           ELSE {
                               id: author.openalex_id, name: author.name
                           }
                       END) AS authors,
                       score
                ORDER BY score DESC
                LIMIT $limit
                    """,
                    seed_hits=seed_records,
                    limit=top_k,
                ).data()
        except (Neo4jError, ServiceUnavailable) as exc:
            raise GraphRetrievalUnavailableError(
                "Neo4j could not complete the graph retrieval request."
            ) from exc

        results: list[tuple[str, float, dict[str, Any]]] = []
        for item in expanded:
            work_id = item.get("id")
            if not isinstance(work_id, str):
                continue
            results.append(
                (
                    work_id.rstrip("/").rsplit("/", 1)[-1],
                    float(item.get("score") or 0.0),
                    {
                        key: value
                        for key, value in item.items()
                        if key != "score"
                    },
                )
            )
        return results
