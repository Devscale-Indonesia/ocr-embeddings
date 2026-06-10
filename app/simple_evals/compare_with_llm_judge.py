# pyright: reportMissingTypeStubs=false

import json
import os
from typing import TypedDict, cast

from chromadb.api.models.Collection import Collection

from app.utils import chroma_client, openai_client

EvalQuestion = tuple[str, str, list[int]]
StrategyResult = tuple[str, float, float, float, float, int]


class Context(TypedDict):
    page_number: int
    text: str


class Judgment(TypedDict):
    answer_accuracy: int
    faithfulness: int
    citation_accuracy: int
    reason: str


answer_model = os.getenv("OPENAI_ANSWER_MODEL", "gpt-5.4")
judge_model = os.getenv("OPENAI_JUDGE_MODEL", "gpt-5.4")

eval_questions: list[EvalQuestion] = [
    (
        "What is the paternity leave policy?",
        "Employees entitled to paternity leave can take two weeks of leave, either as two consecutive weeks or two non-consecutive one-week blocks. Enhanced paternity pay may be available for up to two weeks if the employee qualifies.",
        [33, 34],
    ),
    (
        "What should employees wear at work?",
        "Employees should dress in a manner appropriate to their work. If clothing is inappropriate, a manager may ask the employee to dress differently, and completely inappropriate clothing may require the employee to go home and change.",
        [8],
    ),
    (
        "What is BAC's alcohol and drugs policy?",
        "BAC prohibits being under the influence of alcohol, drugs, or other intoxicating substances at work. Breaches are treated seriously and may amount to gross misconduct.",
        [12, 13],
    ),
    (
        "How long is maternity leave?",
        "Maternity leave lasts for a maximum of 52 weeks.",
        [28, 29],
    ),
    (
        "What happens if redundancy is necessary?",
        "BAC will consult where appropriate, use fair and non-discriminatory selection procedures, and employees with two or more years of employment are entitled to redundancy pay.",
        [62, 63],
    ),
    (
        "Who is eligible for training?",
        "Permanent staff who have completed three months of employment at BAC are eligible for training, subject to line manager approval.",
        [61],
    ),
]

collections = [
    ("Page", chroma_client.get_or_create_collection("ocr_collection")),
    ("Token", chroma_client.get_or_create_collection("ocr_token_chunk_collection")),
    (
        "Sentence",
        chroma_client.get_or_create_collection("ocr_sentence_chunk_collection"),
    ),
    (
        "Recursive",
        chroma_client.get_or_create_collection("ocr_recursive_chunk_collection"),
    ),
    (
        "Semantic",
        chroma_client.get_or_create_collection("ocr_semantic_chunk_collection"),
    ),
]


def get_contexts(
    collection: Collection,
    question: str,
    n_results: int,
) -> list[Context]:
    result = collection.query(
        query_texts=[question],
        n_results=n_results,
    )

    all_metadatas = result["metadatas"]
    all_documents = result["documents"]

    if all_metadatas is None or all_documents is None:
        print("Query did not return metadatas or documents.")
        raise SystemExit

    contexts: list[Context] = []

    for index, document in enumerate(all_documents[0]):
        metadata = all_metadatas[0][index]
        page_number = metadata.get("page_number")

        if not isinstance(page_number, int):
            page_number = 0

        contexts.append(
            {
                "page_number": page_number,
                "text": document,
            }
        )

    return contexts


def build_context_text(contexts: list[Context]) -> str:
    context_parts: list[str] = []

    for context in contexts:
        context_parts.append(f"[page {context['page_number']}]\n{context['text']}")

    return "\n\n".join(context_parts)


def generate_answer(question: str, contexts: list[Context]) -> str:
    if openai_client is None:
        print("OPENAI_API_KEY is missing. Add it to your .env file first.")
        raise SystemExit

    context_text = build_context_text(contexts)

    response = openai_client.chat.completions.create(
        model=answer_model,
        messages=[
            {
                "role": "system",
                "content": "Answer using only the provided context. Include page citations like [page 33]. If the context is insufficient, say you do not know.",
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nContext:\n{context_text}",
            },
        ],
        temperature=0,
    )

    answer = response.choices[0].message.content

    if answer is None:
        return ""

    return answer


def judge_answer(
    question: str,
    expected_answer: str,
    expected_pages: list[int],
    contexts: list[Context],
    actual_answer: str,
) -> Judgment:
    if openai_client is None:
        print("OPENAI_API_KEY is missing. Add it to your .env file first.")
        raise SystemExit

    context_text = build_context_text(contexts)

    response = openai_client.chat.completions.create(
        model=judge_model,
        messages=[
            {
                "role": "system",
                "content": "You are a strict RAG evaluator. Return only valid JSON.",
            },
            {
                "role": "user",
                "content": f"""
Evaluate this RAG answer.

Question:
{question}

Expected answer:
{expected_answer}

Expected citation pages:
{expected_pages}

Retrieved context:
{context_text}

Actual answer:
{actual_answer}

Return JSON with exactly these keys:
- answer_accuracy: 0 or 1
- faithfulness: 0 or 1
- citation_accuracy: 0 or 1
- reason: short string

answer_accuracy is 1 if the actual answer correctly answers the question.
faithfulness is 1 if every claim in the actual answer is supported by retrieved context.
citation_accuracy is 1 if citations in the actual answer point to expected pages.
""",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    judge_text = response.choices[0].message.content

    if judge_text is None:
        return {
            "answer_accuracy": 0,
            "faithfulness": 0,
            "citation_accuracy": 0,
            "reason": "Judge returned no content.",
        }

    judge_data = cast(object, json.loads(judge_text))

    if not isinstance(judge_data, dict):
        return {
            "answer_accuracy": 0,
            "faithfulness": 0,
            "citation_accuracy": 0,
            "reason": "Judge did not return a JSON object.",
        }

    judge_dict = cast(dict[str, object], judge_data)
    answer_accuracy = judge_dict.get("answer_accuracy")
    faithfulness = judge_dict.get("faithfulness")
    citation_accuracy = judge_dict.get("citation_accuracy")
    reason = judge_dict.get("reason")

    if not isinstance(answer_accuracy, int):
        answer_accuracy = 0

    if not isinstance(faithfulness, int):
        faithfulness = 0

    if not isinstance(citation_accuracy, int):
        citation_accuracy = 0

    if not isinstance(reason, str):
        reason = "Judge returned an invalid reason."

    return {
        "answer_accuracy": answer_accuracy,
        "faithfulness": faithfulness,
        "citation_accuracy": citation_accuracy,
        "reason": reason,
    }


def average_context_tokens(
    collection: Collection, questions: list[EvalQuestion]
) -> int:
    total_context_tokens = 0
    n_results = min(5, collection.count())

    for question, _, _ in questions:
        contexts = get_contexts(collection, question, n_results)
        total_context_tokens += sum(
            len(context["text"].split()) for context in contexts
        )

    return round(total_context_tokens / len(questions))


if openai_client is None:
    print("OPENAI_API_KEY is missing. Add it to your .env file first.")
    raise SystemExit

results: list[StrategyResult] = []

for strategy_name, collection in collections:
    document_count = collection.count()

    if document_count == 0:
        print(strategy_name, "collection is empty. Run its indexing script first.")
        print()
        continue

    n_results = min(5, document_count)
    total_answer_accuracy = 0
    total_faithfulness = 0
    total_citation_accuracy = 0

    print("Evaluating", strategy_name)

    for question, expected_answer, expected_pages in eval_questions:
        contexts = get_contexts(collection, question, n_results)
        actual_answer = generate_answer(question, contexts)
        judgment = judge_answer(
            question,
            expected_answer,
            expected_pages,
            contexts,
            actual_answer,
        )

        total_answer_accuracy += int(judgment["answer_accuracy"])
        total_faithfulness += int(judgment["faithfulness"])
        total_citation_accuracy += int(judgment["citation_accuracy"])

        print("question:", question)
        print("answer:", actual_answer)
        print("judgment:", judgment)
        print()

    question_count = len(eval_questions)
    answer_accuracy = total_answer_accuracy / question_count
    faithfulness = total_faithfulness / question_count
    citation_accuracy = total_citation_accuracy / question_count
    context_tokens = average_context_tokens(collection, eval_questions)

    results.append(
        (
            strategy_name,
            answer_accuracy,
            faithfulness,
            citation_accuracy,
            context_tokens,
            document_count,
        )
    )

if not results:
    print("No collections are ready to compare.")
    raise SystemExit

ranked_results = sorted(
    results,
    key=lambda result: (-result[1], -result[2], -result[3], result[4]),
)

print("LLM judge leaderboard")
print("Strategy   Answer   Faithful   Citation   Avg tokens   Documents")

for (
    strategy_name,
    answer_accuracy,
    faithfulness,
    citation_accuracy,
    context_tokens,
    document_count,
) in ranked_results:
    print(
        strategy_name.ljust(10),
        str(round(answer_accuracy, 3)).ljust(8),
        str(round(faithfulness, 3)).ljust(10),
        str(round(citation_accuracy, 3)).ljust(10),
        str(context_tokens).ljust(12),
        document_count,
    )

best_strategy = ranked_results[0][0]

print()
print("Best strategy by LLM judge:", best_strategy)
