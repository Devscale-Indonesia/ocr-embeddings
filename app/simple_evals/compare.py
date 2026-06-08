# pyright: reportMissingTypeStubs=false

from chromadb.api.models.Collection import Collection

from app.utils import chroma_client

EvalQuestion = tuple[str, list[int]]
StrategyResult = tuple[str, float, int, int]

eval_questions: list[EvalQuestion] = [
    ("What is the paternity leave policy?", [33, 34]),
    ("What should employees wear at work?", [8]),
    ("What is BAC's alcohol and drugs policy?", [12, 13]),
    ("How long is maternity leave?", [28, 29]),
    ("What happens if redundancy is necessary?", [62, 63]),
    ("Who is eligible for training?", [61]),
]

page_collection = chroma_client.get_or_create_collection("ocr_collection")
collections = [
    ("Page", page_collection),
    ("Token", chroma_client.get_or_create_collection("ocr_token_chunk_collection")),
    ("Sentence", chroma_client.get_or_create_collection("ocr_sentence_chunk_collection")),
    ("Recursive", chroma_client.get_or_create_collection("ocr_recursive_chunk_collection")),
    ("Semantic", chroma_client.get_or_create_collection("ocr_semantic_chunk_collection")),
]


def get_retrieved_pages_and_documents(
    collection: Collection,
    question: str,
    n_results: int,
) -> tuple[list[int], list[str]]:
    result = collection.query(
        query_texts=[question],
        n_results=n_results,
    )

    all_metadatas = result["metadatas"]
    all_documents = result["documents"]

    if all_metadatas is None or all_documents is None:
        print("Query did not return metadatas or documents.")
        raise SystemExit

    retrieved_pages: list[int] = []

    for metadata in all_metadatas[0]:
        page_number = metadata.get("page_number")

        if isinstance(page_number, int):
            retrieved_pages.append(page_number)

    return retrieved_pages, all_documents[0]


def recall_at_5(collection: Collection, questions: list[EvalQuestion]) -> float:
    total_recall = 0
    n_results = min(5, collection.count())

    for question, expected_pages in questions:
        retrieved_pages, _ = get_retrieved_pages_and_documents(collection, question, n_results)
        found_expected_page = False

        for page_number in retrieved_pages:
            if page_number in expected_pages:
                found_expected_page = True

        if found_expected_page:
            total_recall += 1

    return total_recall / len(questions)


def average_context_tokens(collection: Collection, questions: list[EvalQuestion]) -> int:
    total_context_tokens = 0
    n_results = min(5, collection.count())

    for question, _ in questions:
        _, documents = get_retrieved_pages_and_documents(collection, question, n_results)
        total_context_tokens += sum(len(document.split()) for document in documents)

    return round(total_context_tokens / len(questions))


results: list[StrategyResult] = []

for strategy_name, collection in collections:
    document_count = collection.count()

    if document_count == 0:
        print(strategy_name, "collection is empty. Run its indexing script first.")
        print()
        continue

    recall = recall_at_5(collection, eval_questions)
    context_tokens = average_context_tokens(collection, eval_questions)
    results.append((strategy_name, recall, context_tokens, document_count))

if not results:
    print("No collections are ready to compare.")
    raise SystemExit

ranked_results = sorted(
    results,
    key=lambda result: (-result[1], result[2]),
)

print("Strategy leaderboard")
print("Strategy   Recall@5   Avg tokens   Documents")

for strategy_name, recall, context_tokens, document_count in ranked_results:
    print(
        strategy_name.ljust(10),
        str(round(recall, 3)).ljust(10),
        str(context_tokens).ljust(12),
        document_count,
    )

best_strategy, best_recall, best_context_tokens, _ = ranked_results[0]

print()
print("Best strategy:", best_strategy)
print("Best recall@5:", round(best_recall, 3))
print("Best avg context tokens:", best_context_tokens)

page_result = next((result for result in results if result[0] == "Page"), None)

if page_result is not None and best_strategy != "Page":
    _, page_recall, page_context_tokens, _ = page_result

    if best_recall >= page_recall and best_context_tokens < page_context_tokens:
        print(best_strategy, "is better than page-level retrieval.")
    else:
        print("Page-level retrieval is good enough.")
