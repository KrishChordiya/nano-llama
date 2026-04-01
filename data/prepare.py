import os
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm


# =========================
# 1. Configuration
# =========================
tokenizer_path = "./tokenizer/tokenizer.json"
dataset_name = "roneneldan/TinyStories"
out_dir = "./data/tinystories"
os.makedirs(out_dir, exist_ok=True)

SEED = 42
BOS_ID = 1
EOS_ID = 2

# =========================
# 2. Load Tokenizer
# =========================
print(f"Loading tokenizer from {tokenizer_path}...")

tokenizer = Tokenizer.from_file(tokenizer_path)


def encode_batch(texts):
    return [enc.ids for enc in tokenizer.encode_batch(texts, add_special_tokens=False)]


vocab_size = tokenizer.get_vocab_size()

print(f"Vocab size: {vocab_size}")

# =========================
# 3. Choose Safe dtype
# =========================
dtype = np.uint16 if vocab_size < 65536 else np.uint32
print(f"Using dtype: {dtype}")


# =========================
# 4. Processing Function
# =========================
def process_batch(examples):
    ids_batch = encode_batch(examples["text"])

    # Add BOS/EOS
    ids_batch = [[BOS_ID] + ids + [EOS_ID] for ids in ids_batch]

    return {"ids": ids_batch}


# =========================
# 5. Load Dataset (Resilient Mode)
# =========================
print("Loading TinyStories dataset...")
dataset = load_dataset(dataset_name, streaming=True)

# =========================
# 6. Tokenize + Save (Memory Efficient)
# =========================
stats = {}

for split, dset in dataset.items():
    print(f"\nProcessing {split} split...")

    # Shuffle stories, not tokens
    dset = dset.shuffle(seed=42)

    # Reduce num_proc to 2 if your CPU is struggling/freezing
    tokenized = dset.map(process_batch, batched=True, remove_columns=["text"])

    # Calculate total length safely
    print(f"Counting tokens for {split}...")
    split_token_count = 0
    for entry in tokenized:
        split_token_count += len(entry["ids"])

    stats[split] = split_token_count

    # Save to Binary
    filename = os.path.join(out_dir, f"{split}.bin")
    arr = np.memmap(filename, dtype=np.uint16, mode="w+", shape=(split_token_count,))

    idx = 0
    for entry in tqdm(tokenized, desc=f"Writing {filename}"):
        ids = entry["ids"]
        arr[idx : idx + len(ids)] = ids
        idx += len(ids)

    arr.flush()
    print(f"Finished {split}: {split_token_count:,}")

# =========================
# 7. Final Summary
# =========================
print("\n" + "=" * 30)
print("PROJECT METRICS")
print("=" * 30)
total_tokens = sum(stats.values())
print(f"Dataset: TinyStories (Llama-2 Tokenizer)")
for split, count in stats.items():
    print(f"- {split.capitalize()} Tokens: {count:,}")
print(f"**Total Training Corpus: {total_tokens:,} tokens**")
print("=" * 30)
