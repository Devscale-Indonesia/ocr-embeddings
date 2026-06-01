import base64
from pathlib import Path

from app.utils import chroma_client, mistral_client

collection = chroma_client.get_or_create_collection("ocr_collection")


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

    output_dir = Path("ocr-output")
    output_dir.mkdir(exist_ok=True)

    for page in ocr_result.pages:
        text = page.markdown
        (output_dir / f"page_{page.index}.md").write_text(text)

        collection.add(
            ids=[str(page.index)],
            documents=[text],
            metadatas=[
                {
                    "page_number": page.index,
                    "document_name": "employee-handbook.pdf",
                },
            ],
        )
