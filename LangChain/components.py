from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from transformers import AutoTokenizer


""" Splitter """
tokenizer_id = 'vinai/PhoGPT-4B-Chat'
tokenizer = AutoTokenizer.from_pretrained(
    tokenizer_id
)

splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer = tokenizer,
    chunk_size= 2048,
    chunk_overlap = 512,
    separators = ["\n\n", "\n", "Điều", ".", " ", ""]
)
