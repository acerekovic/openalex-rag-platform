"""Prepare OpenAlex records and split their fields into retrieval chunks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.api.schemas import DocumentChunk


def reconstruct_abstract(inverted_index: Any) -> str:
    """Reconstruct an abstract from OpenAlex's token-to-position representation.

    Args:
        inverted_index: OpenAlex abstract inverted index.

    Returns:
        The reconstructed abstract text, or an empty string if no tokens exist.
    """
    if not isinstance(inverted_index, dict):
        return ""
    positions: dict[int, str] = {}
    for token, indexes in inverted_index.items():
        if isinstance(token, str) and isinstance(indexes, list):
            for index in indexes:
                if isinstance(index, int) and index >= 0:
                    positions[index] = token
    if not positions:
        return ""
    return " ".join(
        positions.get(index, "") for index in range(max(positions) + 1)
    ).strip()


def prepare_work(work: dict[str, Any]) -> dict[str, Any]:
    """Prepare a raw OpenAlex work for retrieval and graph indexing.

    Shortens the work ID, reconstructs the abstract, and selects the author,
    topic, reference, publication, and source fields. This does not create
    chunks or embeddings.

    Args:
        work: Raw OpenAlex work record containing a non-empty ``id``.

    Returns:
        A dictionary containing the prepared work ID, title, abstract,
        publication metadata, authors, topics, references, and source.

    Raises:
        ValueError: If the record has no non-empty OpenAlex work ID.
    """
    raw_id = work.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError("OpenAlex work is missing its id")

    authorships = work.get("authorships")
    authors = []
    if isinstance(authorships, list):
        for authorship in authorships:
            author = (
                authorship.get("author")
                if isinstance(authorship, dict)
                else None
            )
            if isinstance(author, dict) and author.get("id"):
                authors.append(
                    {"id": author["id"], "name": author.get("display_name", "")}
                )

    topics = work.get("topics")
    if not isinstance(topics, list):
        topics = work.get("concepts", [])
    prepared_topics = (
        [
            {"id": topic["id"], "name": topic.get("display_name", "")}
            for topic in topics
            if isinstance(topic, dict) and topic.get("id")
        ]
        if isinstance(topics, list)
        else []
    )

    primary_location = work.get("primary_location") or {}
    source = (
        primary_location.get("source")
        if isinstance(primary_location, dict)
        else {}
    )
    return {
        "id": raw_id.rstrip("/").rsplit("/", 1)[-1],
        "openalex_id": raw_id,
        "title": work.get("title") or "Untitled work",
        "publication_year": work.get("publication_year"),
        "publication_date": work.get("publication_date"),
        "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
        "cited_by_count": work.get("cited_by_count", 0),
        "authors": authors,
        "topics": prepared_topics,
        "referenced_works": [
            item
            for item in work.get("referenced_works", [])
            if isinstance(item, str)
        ],
        "source": source.get("display_name", "")
        if isinstance(source, dict)
        else "",
    }


def _split_text(text: str, max_chunk_chars: int) -> list[str]:
    """Splits plain text into whitespace-delimited chunks within a limit.

    Args:
        text: Text to split.
        max_chunk_chars: Maximum target character count per chunk.

    Returns:
        Text chunks preserving all input words.
    """
    if max_chunk_chars < 1:
        raise ValueError("max_chunk_chars must be positive")

    chunks: list[str] = []
    current_words: list[str] = []
    current_length = 0
    for word in text.split():
        additional_length = len(word) + (1 if current_words else 0)
        if (
            current_words
            and current_length + additional_length > max_chunk_chars
        ):
            chunks.append(" ".join(current_words))
            current_words = []
            current_length = 0
            additional_length = len(word)
        current_words.append(word)
        current_length += additional_length
    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def chunks_for_work(
    work: dict[str, Any],
    max_chunk_chars: int = 1200,
) -> list[DocumentChunk]:
    """Creates plain-text retrieval chunks from a prepared OpenAlex work.

    Args:
        work: Prepared OpenAlex work record.
        max_chunk_chars: Maximum target character count per chunk.

    Returns:
        Plain-text chunks with work metadata attached to each chunk.

    Raises:
        ValueError: If ``max_chunk_chars`` is less than one.
    """
    authors = ", ".join(
        author["name"] for author in work["authors"] if author["name"]
    )
    topics = ", ".join(
        topic["name"] for topic in work["topics"] if topic["name"]
    )
    content = "\n".join(
        (
            f"Title: {work['title']}",
            f"Authors: {authors}",
            f"Topics: {topics}",
            f"Publication year: {work['publication_year'] or ''}",
            f"Source: {work['source']}",
            f"Abstract: {work['abstract']}",
        )
    )
    text_chunks = _split_text(content, max_chunk_chars)
    work_metadata = {
        "openalex_id": work["openalex_id"],
        "title": work["title"],
        "publication_year": work["publication_year"],
        "abstract": work["abstract"],
        "authors": work["authors"],
        "topics": work["topics"],
        "source": work["source"],
        "referenced_works": work["referenced_works"],
    }
    return [
        DocumentChunk(
            chunk_id=f"{work['id']}#c{index:03d}",
            doc_id=work["id"],
            content=text,
            metadata={
                "char_count": len(text),
                "has_code": False,
                **work_metadata,
            },
        )
        for index, text in enumerate(text_chunks)
    ]


class MarkdownChunker:
    """Splits Markdown while preserving heading context and code blocks."""

    def __init__(self, max_chunk_chars: int = 1200) -> None:
        """Initialize the chunker.

        Args:
            max_chunk_chars: Maximum target character count per chunk.
        """
        self.max_chunk_chars = max_chunk_chars

    def chunk_file(
        self, file_path: Path | str, doc_id: str | None = None
    ) -> list[DocumentChunk]:
        """Read a Markdown file and split it into structured chunks.

        Args:
            file_path: Path to the Markdown file.
            doc_id: Optional document ID; defaults to the file stem.

        Returns:
            Chunks created from the file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        content = path.read_text(encoding="utf-8")
        assigned_id = doc_id or path.stem
        return self.chunk_text(content=content, doc_id=assigned_id)

    def chunk_text(self, content: str, doc_id: str) -> list[DocumentChunk]:
        """Split Markdown text into structured chunks.

        Args:
            content: Markdown text to split.
            doc_id: ID to assign to each resulting chunk.

        Returns:
            Chunks containing the text and its heading hierarchy.
        """
        lines = content.splitlines()
        chunks: list[DocumentChunk] = []

        heading_stack: list[str] = []
        current_blocks: list[str] = []
        current_lines: list[str] = []
        in_code_block = False
        code_fence = ""

        heading_re = re.compile(r"^(#{1,6})\s+(.+)$")

        for line in lines:
            stripped = line.strip()

            # 1. Handle Code Fences (``` or ~~~)
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fence_tag = stripped[:3]
                if in_code_block and not stripped.startswith(code_fence):
                    current_lines.append(line)
                    continue

                if in_code_block:
                    current_lines.append(line)
                    current_blocks.append("\n".join(current_lines))
                    current_lines = []
                    in_code_block = False
                    code_fence = ""
                    continue

                # Flush any regular text before entering code block
                if current_lines:
                    current_blocks.append("\n".join(current_lines))
                    current_lines = []
                in_code_block = True
                code_fence = fence_tag
                current_lines.append(line)
                continue

            # If inside a code block, keep collecting lines
            if in_code_block:
                current_lines.append(line)
                continue

            # 2. Handle Markdown Headings (outside code blocks)
            match = heading_re.match(stripped)
            if match:
                # Flush previous lines and create chunks from pending blocks
                if current_lines:
                    current_blocks.append("\n".join(current_lines))
                    current_lines = []

                if current_blocks:
                    chunks.extend(
                        self._create_chunks_from_blocks(
                            doc_id=doc_id,
                            section_path=heading_stack,
                            blocks=current_blocks,
                            start_index=len(chunks),
                        )
                    )
                    current_blocks = []

                # Update heading breadcrumbs
                level = len(match.group(1))
                title = match.group(2).strip()
                if level <= len(heading_stack):
                    heading_stack = heading_stack[: level - 1]
                heading_stack.append(title)
                continue

            # 3. Handle Paragraph Separations (empty lines)
            if stripped:
                current_lines.append(line)
                continue
            if current_lines:
                current_blocks.append("\n".join(current_lines))
                current_lines = []

        # Flush any remaining lines at the end of file
        if current_lines:
            current_blocks.append("\n".join(current_lines))

        if current_blocks:
            chunks.extend(
                self._create_chunks_from_blocks(
                    doc_id=doc_id,
                    section_path=heading_stack,
                    blocks=current_blocks,
                    start_index=len(chunks),
                )
            )

        return chunks

    def _create_chunks_from_blocks(
        self,
        doc_id: str,
        section_path: list[str],
        blocks: list[str],
        start_index: int,
    ) -> list[DocumentChunk]:
        """Pack text blocks into chunks within the configured character limit.

        Args:
            doc_id: ID assigned to each chunk.
            section_path: Heading hierarchy associated with the blocks.
            blocks: Paragraphs and code blocks to pack.
            start_index: Index to use for the first generated chunk.

        Returns:
            Chunks containing the packed blocks.
        """
        chunks: list[DocumentChunk] = []
        current_chunk_blocks: list[str] = []
        current_chars = 0
        chunk_idx = start_index

        for block in blocks:
            block_len = len(block)

            # If adding this block exceeds limit, finalize the previous chunk
            if (
                current_chars + block_len
            ) > self.max_chunk_chars and current_chunk_blocks:
                content_str = "\n\n".join(current_chunk_blocks).strip()
                if content_str:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_id}#c{chunk_idx:03d}",
                            doc_id=doc_id,
                            content=content_str,
                            section_path=list(section_path),
                            metadata={
                                "char_count": len(content_str),
                                "has_code": "```" in content_str
                                or "~~~" in content_str,
                            },
                        )
                    )
                    chunk_idx += 1
                current_chunk_blocks = []
                current_chars = 0

            current_chunk_blocks.append(block)
            current_chars += block_len

        # Finalize the last chunk
        if current_chunk_blocks:
            content_str = "\n\n".join(current_chunk_blocks).strip()
            if content_str:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}#c{chunk_idx:03d}",
                        doc_id=doc_id,
                        content=content_str,
                        section_path=list(section_path),
                        metadata={
                            "char_count": len(content_str),
                            "has_code": "```" in content_str
                            or "~~~" in content_str,
                        },
                    )
                )

        return chunks
