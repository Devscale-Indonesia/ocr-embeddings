from app.utils import chroma_client

collection = chroma_client.get_or_create_collection("ocr_collection")

result = collection.query(
    query_texts=["What is the paternity leave policy"],
    n_results=1,
)

print(result)
