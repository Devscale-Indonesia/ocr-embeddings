import base64

from app.chunker import chunk_recursively
from app.utils import chroma_client, mistral_client

collection = chroma_client.get_or_create_collection("ocr_recursive_chunk_collection")


with open("employee-handbook.pdf", "rb") as file:
    base64_pdf = base64.b64encode(file.read()).decode("utf-8")

    ocr_result = mistral_client.ocr.process(
        model="mistral-ocr-2512",
        document={
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{base64_pdf}",
        },
        include_image_base64=True,
    )

    for page in ocr_result.pages:
        text = page.markdown
        chunks = chunk_recursively(text)

        for chunk_index, chunk in enumerate(chunks):
            collection.add(
                ids=[f"page-{page.index}-chunk-{chunk_index}"],
                documents=[chunk.text],
                metadatas=[
                    {
                        "page_number": page.index,
                        "document_name": "employee-handbook.pdf",
                        "chunk_index": chunk_index,
                        "chunking_strategy": "recursive",
                        "start_index": chunk.start_index,
                        "end_index": chunk.end_index,
                        "token_count": chunk.token_count,
                    },
                ],
            )
