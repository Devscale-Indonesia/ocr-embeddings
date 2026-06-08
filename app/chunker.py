from chonkie import RecursiveChunker, SemanticChunker, SentenceChunker, TokenChunker


def chunk_by_tokens(
    text: str,
    tokenizer: str = "character",
    chunk_size: int = 512,
    chunk_overlap: int | float = 0,
):
    chunker = TokenChunker(
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = chunker.chunk(text)
    return chunks


def chunk_by_sentences(
    text: str,
    tokenizer: str = "character",
    chunk_size: int = 512,
    chunk_overlap: int = 0,
    min_sentences_per_chunk: int = 1,
):
    chunker = SentenceChunker(
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_sentences_per_chunk=min_sentences_per_chunk,
    )

    chunks = chunker.chunk(text)
    return chunks


def chunk_recursively(
    text: str,
    tokenizer: str = "character",
    chunk_size: int = 512,
    min_characters_per_chunk: int = 24,
):
    chunker = RecursiveChunker(
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        min_characters_per_chunk=min_characters_per_chunk,
    )

    chunks = chunker.chunk(text)
    return chunks


def chunk_semantically(
    text: str,
    embedding_model: str = "minishlab/potion-base-32M",
    threshold: float = 0.8,
    chunk_size: int = 512,
    similarity_window: int = 3,
    skip_window: int = 0,
):
    chunker = SemanticChunker(
        embedding_model=embedding_model,
        threshold=threshold,
        chunk_size=chunk_size,
        similarity_window=similarity_window,
        skip_window=skip_window,
    )

    chunks = chunker.chunk(text)
    return chunks
