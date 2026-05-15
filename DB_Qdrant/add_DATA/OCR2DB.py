import os
import re
import torch
from pdf2image import convert_from_path
from BigProject.DB_Qdrant.QdrantDB import Qdrant
from BigProject.Models.OCR.ocr import model_ocr, tokenizer_ocr, prompt
from BigProject.Models.OCR.pre_processing_image import load_image
from BigProject.LangChain.components import splitter
from BigProject.Models.Embedding.embedding_model import embed_model
from BigProject.Models.LLM.CEREBRAS.Cerebras import cerebras_client
from BigProject.Models.LLM.CEREBRAS.CerebrasPrompt import reverse_hyde_prompt

qdrant = Qdrant()

data4OCR_path = r'vietnamese-legal-rag/DATA/data4OCR'

for pdf_doc in os.listdir(data4OCR_path):
    path_pdf_doc = os.path.join(data4OCR_path, pdf_doc)

    images = convert_from_path(pdf_path= path_pdf_doc, poppler_path= '')

    ori_doc = ""
    for image in images:
        pixel_values = load_image(image, max_num=6).to(torch.bfloat16).cuda()
        generation_config = dict(max_new_tokens=1024, do_sample=False, num_beams=3, repetition_penalty=1)
        response, history = model_ocr.chat(tokenizer_ocr, pixel_values, prompt, generation_config, history=None,
                                       return_history=True)

        ori_doc = ori_doc + response + "\n"

    ori_doc = re.sub("\D{2}Nơi nhận:\D{2}[\s\S]*", "",ori_doc)
    ori_doc = re.sub("```markdown\n[0-100]\n", "", ori_doc)
    ori_doc = re.sub("```markdown", '', ori_doc)
    ori_doc = re.sub("```", "", ori_doc)
    ori_doc = re.sub("\ \*{2}", "", ori_doc)

    documents = splitter.create_documents([ori_doc], metadatas=[
        {
            "source": "OCR"
        }
    ])

    for document in documents:
        original_text = document.page_content
        metadata = document.metadata["source"]

        response = cerebras_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": reverse_hyde_prompt
                },
                {
                    "role": "user",
                    "content": original_text
                }
            ],
            model='Llama-3.3-70B',
            n=1,
            presence_penalty=1,
            temperature=0.5,
            top_p=0.9,
            stream=False,
        )

        hypo_question = response.choices[0].message.content.strip()

        vector = embed_model.encode(hypo_question)

        qdrant.add_data(vector= vector,
                        original_text = original_text,
                        source= metadata)
