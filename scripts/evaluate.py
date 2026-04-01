import os
import csv
import glob
import math
import torch
import numpy as np
from model.transformer import Transformer
from model.config import ModelArgs

# =========================
# 1. Configuration
# =========================
CHECKPOINT_DIR = "train_out_dir/run2"
VAL_DATA_PATH = "data/tinystories/validation.bin"
LOG_FILE = "train_out_dir/run2/eval_log.csv"

# Evaluation params
EVAL_BATCH_SIZE = 4  # Keep at 4 to match your KV-Cache max_batch_size limits
EVAL_ITERS = (
    200  # Number of batches to test per checkpoint (200 * 4 * 512 = ~400k tokens)
)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.bfloat16)

# =========================
# 2. Setup Data Loader
# =========================
print(f"Loading validation data from {VAL_DATA_PATH}...")
val_data = np.memmap(VAL_DATA_PATH, dtype=np.uint16, mode="r")


def get_val_batch():
    ix = torch.randint(len(val_data) - 512, (EVAL_BATCH_SIZE,))
    x = torch.stack(
        [torch.from_numpy((val_data[i : i + 512]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy((val_data[i + 1 : i + 512 + 1]).astype(np.int64)) for i in ix]
    )
    return x.to(device), y.to(device)


# =========================
# 3. Initialize CSV
# =========================
# Check which checkpoints have already been evaluated so we don't repeat work
evaluated_ckpts = set()
if os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode="r") as f:
        reader = csv.reader(f)
        next(reader, None)  # Skip header
        for row in reader:
            if row:
                evaluated_ckpts.add(row[0])
else:
    with open(LOG_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["checkpoint", "step", "val_loss", "perplexity"])

# =========================
# 4. Find Checkpoints
# =========================
# Get all .pt files and sort them by step number
ckpt_files = glob.glob(os.path.join(CHECKPOINT_DIR, "*.pt"))
ckpt_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))

if not ckpt_files:
    print(f"No checkpoints found in {CHECKPOINT_DIR}/")
    exit()

# =========================
# 5. Evaluation Loop
# =========================
# Initialize a blank model (we will load weights into it)
model_args = ModelArgs(vocab_size=32000, n_layers=12, dim=768, max_seq_len=512)
model = Transformer(model_args).to(device)

for ckpt_path in ckpt_files:
    ckpt_name = os.path.basename(ckpt_path)

    if ckpt_name in evaluated_ckpts:
        print(f"Skipping {ckpt_name} (already evaluated).")
        continue

    print(f"\nEvaluating {ckpt_name}...")

    # Load weights
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    step = checkpoint["step"]

    # Put model in evaluation mode
    model.eval()

    total_loss = 0.0

    # Disable gradient tracking to save VRAM and speed up math
    with torch.no_grad():
        for i in range(EVAL_ITERS):
            X, Y = get_val_batch()
            # start_pos=0 is required because we are passing the full sequence at once
            logits, loss = model(X, start_pos=0, targets=Y)
            total_loss += loss.item()

            if i % 50 == 0 and i > 0:
                print(f"  Batch {i}/{EVAL_ITERS}...")

    # Calculate metrics
    avg_loss = total_loss / EVAL_ITERS
    perplexity = math.exp(avg_loss)

    print(
        f"Result for {ckpt_name} | Val Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f}"
    )

    # Log to CSV
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([ckpt_name, step, f"{avg_loss:.4f}", f"{perplexity:.2f}"])

print("\nEvaluation Complete! Check eval_log.csv for your stats.")
