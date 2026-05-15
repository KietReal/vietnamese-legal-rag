from transformers import AutoModel, AutoTokenizer
import torch

model_ocr = AutoModel.from_pretrained(
    "5CD-AI/Vintern-1B-v3_5",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    use_flash_attn=False,
).eval().cuda()

tokenizer_ocr = AutoTokenizer.from_pretrained("5CD-AI/Vintern-1B-v3_5",
										  trust_remote_code=True, use_fast=False)

prompt = """<image>
Trích xuất toàn bộ văn bản trong ảnh và trả về dưới dạng Markdown.
Tuân thủ tuyệt đối các yêu cầu sau:
1. Không sử dụng định dạng in đậm (**) cho các đầu mục số (ví dụ: 1., 2.) hoặc chữ cái (ví dụ: a), b)). Giữ nguyên định dạng văn bản thường cho các mục này.
2. Dừng trích xuất ngay lập tức khi gặp phần ký tên. Không trích xuất phần phụ lục phía sau."""