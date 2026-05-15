from datasets import load_dataset

dataset = load_dataset('NghiemAbe/QQP_triplet', split='train').shuffle(seed=42)

train_test_split = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = train_test_split['train']
valid_dataset = train_test_split['test']