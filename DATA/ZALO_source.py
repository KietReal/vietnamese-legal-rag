import json
import re

""" Load data """
with open('legal_corpus.json', 'r') as f:
    zalo_dataset = json.load(f)

""" PreProcessing """
def format_legal_text(text: str):
    text = re.sub(r'\.\s*(Điều \d+)', r'.\n\n\1', text)

    formatted_lines = []
    lines = text.split('\n')

    for line in lines:
        line = line.strip()
        if not line:
            formatted_lines.append("")
            continue

        if re.match(r'^\d+\.', line):
            indent = " "
        elif re.match(r'^[a-zđ]\)', line):
            indent = "  "
        elif line.startswith('-') or line.startswith('–'):
            indent = "   "
        else:
            indent = ""

        formatted_lines.append(indent + line)

    return "\n".join(formatted_lines)

ZL_dataset = []

for datas in zalo_dataset:
    text = 'Số: ' + datas['law_id'] + '\n'
    for data in datas['articles']:
        text = text + data['title'] + ':\n' + data['text'].replace('\xa0','')
        text = format_legal_text(text=text)

    ZL_dataset.append(text)