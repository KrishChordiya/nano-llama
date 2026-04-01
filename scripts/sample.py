import os
import time
import torch
from torch.nn import functional as F

# Drop the heavy 'transformers' library and use the lightweight backend
from tokenizers import Tokenizer

from model.transformer import Transformer
from model.config import ModelArgs

# =========================
# 1. Configuration
# =========================
CHECKPOINT_PATH = "train_out_dir/run2/step_15000.pt"  # Update to your actual checkpoint
TOKENIZER_PATH = "./tokenizer/tokenizer.json"

PROMPT = "In the dark forest, the brave cat"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 40

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.bfloat16)


# =========================
# 2. Top-K Sampling Logic
# =========================
def sample_next_token(logits, temperature=1.0, top_k=None):
    logits = logits[:, -1, :] / temperature

    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# =========================
# 3. Load Tokenizer & Model
# =========================
print(f"Loading lightweight tokenizer from {TOKENIZER_PATH}...")
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

print(f"Loading model from {CHECKPOINT_PATH}...")
model_args = ModelArgs(vocab_size=32000, n_layers=12, dim=768, max_seq_len=512)
model = Transformer(model_args).to(device)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()  # Activates your KV Cache

# =========================
# 4. Generation Loop
# =========================
print("\n" + "=" * 50)
print(f"PROMPT: {PROMPT}")
print("=" * 50 + "\n")

prompt_ids = tokenizer.encode(PROMPT).ids
tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)

# Decode the prompt exactly as the tokenizer sees it to set our baseline
printed_text = tokenizer.decode(prompt_ids)
print(printed_text, end="", flush=True)

t0 = time.time()

with torch.no_grad():
    # Phase 1: Prefill the KV Cache
    logits, _ = model(tokens, start_pos=0)
    next_token = sample_next_token(logits, TEMPERATURE, TOP_K)
    tokens = torch.cat((tokens, next_token), dim=1)

    # CONTINUOUS DECODING: Decode everything, print only the difference
    full_text = tokenizer.decode(tokens[0].tolist())
    new_text = full_text[len(printed_text) :]
    print(new_text, end="", flush=True)
    printed_text = full_text

    # Phase 2: Token-by-token generation
    safe_max_tokens = 512 - tokens.shape[1]

    for _ in range(safe_max_tokens):
        start_pos = tokens.shape[1] - 1
        curr_token = tokens[:, -1:]

        logits, _ = model(curr_token, start_pos=start_pos)
        next_token = sample_next_token(logits, TEMPERATURE, TOP_K)

        tokens = torch.cat((tokens, next_token), dim=1)

        # CONTINUOUS DECODING
        full_text = tokenizer.decode(tokens[0].tolist())
        new_text = full_text[len(printed_text) :]
        print(new_text, end="", flush=True)
        printed_text = full_text

        # Stop naturally when the model predicts the End-Of-Sequence token (2)
        if next_token.item() == 2:
            print("\n\n[Story Complete!]")
            break

t1 = time.time()
print("\n\n" + "=" * 50)
print(f"Generation finished in {t1-t0:.2f} seconds.")
print(f"Speed: {MAX_NEW_TOKENS / (t1-t0):.2f} tokens/sec")
