from datasets import load_dataset
import re

""" Load data from Hugging Face"""
dataset_id = 'kiil-lab/vietnamese-law-corpus'
dataset = load_dataset(dataset_id, split='train')

""" Preprocessing """
def process(text: str):
    text = text.replace('*', '')
    text = text.replace('|', '')
    text = text.replace('---', '')
    text = text.replace('\\_', '')
    text = re.sub(" {4,}", ' ', text)
    text = re.sub("^\s+$", '\n', text)
    text = re.sub("\n{3,}", '\n\n', text)
    text = text.strip()
    return text

def preProcessing(rows):
    clean_rows = []
    for row in rows['markdown']:
        row = process(row)
        clean_rows.append(row)

    return {"markdown": clean_rows}

HF_dataset = dataset.map(preProcessing, batched=True,
                      batch_size=2000, remove_columns=['doc_id'])