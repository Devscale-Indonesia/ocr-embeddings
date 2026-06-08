import time

from app.utils import chroma_client

collection = chroma_client.get_or_create_collection("ocr_recursive_chunk_collection")
document_count = collection.count()

if document_count == 0:
    print("ocr_recursive_chunk_collection is empty. Run: uv run python -m app.chunking.recursive")
    raise SystemExit

eval_questions = [
    ("What is the paternity leave policy?", [33, 34]),
    ("What should employees wear at work?", [8]),
    ("What is BAC's alcohol and drugs policy?", [12, 13]),
    ("How long is maternity leave?", [28, 29]),
    ("What happens if redundancy is necessary?", [62, 63]),
    ("Who is eligible for training?", [61]),
]

total_recall = 0
total_mrr = 0
total_context_precision = 0
total_latency = 0
total_context_tokens = 0
k = 5
n_results = min(k, document_count)

for question, expected_pages in eval_questions:
    start_time = time.perf_counter()
    result = collection.query(
        query_texts=[question],
        n_results=n_results,
    )
    latency = time.perf_counter() - start_time

    all_metadatas = result["metadatas"]
    all_documents = result["documents"]

    if all_metadatas is None or all_documents is None:
        print("Query did not return metadatas or documents.")
        raise SystemExit

    metadatas = all_metadatas[0]
    documents = all_documents[0]
    retrieved_pages: list[int] = []

    for metadata in metadatas:
        page_number = metadata.get("page_number")

        if isinstance(page_number, int):
            retrieved_pages.append(page_number)

    relevant_results = 0
    first_relevant_rank = None

    for index, page_number in enumerate(retrieved_pages):
        if page_number in expected_pages:
            relevant_results += 1

            if first_relevant_rank is None:
                first_relevant_rank = index + 1

    recall = 1 if relevant_results > 0 else 0
    mrr = 1 / first_relevant_rank if first_relevant_rank else 0
    context_precision = relevant_results / len(retrieved_pages)
    context_tokens = sum(len(document.split()) for document in documents)

    total_recall += recall
    total_mrr += mrr
    total_context_precision += context_precision
    total_latency += latency
    total_context_tokens += context_tokens

    print(question)
    print("expected_pages:", expected_pages)
    print("retrieved_pages:", retrieved_pages)
    print("recall@5:", recall)
    print("mrr:", round(mrr, 3))
    print("context_precision:", round(context_precision, 3))
    print("latency_seconds:", round(latency, 3))
    print()

question_count = len(eval_questions)

print("collection:", "ocr_recursive_chunk_collection")
print("documents:", document_count)
print("average_recall@5:", round(total_recall / question_count, 3))
print("average_mrr:", round(total_mrr / question_count, 3))
print("average_context_precision:", round(total_context_precision / question_count, 3))
print("average_latency_seconds:", round(total_latency / question_count, 3))
print("average_context_tokens:", round(total_context_tokens / question_count))
