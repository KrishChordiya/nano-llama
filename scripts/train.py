import os
import csv
import math
import time
import random
import torch
import numpy as np

from model.transformer import Transformer
from model.config import ModelArgs, TrainingArgs
from data.loader import DataPrefetcher

# =========================
# 1. Setup & Configuration
# =========================
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

train_args = TrainingArgs(
    batch_size=4,
    gradient_accum_steps=16,
)

model_args = ModelArgs(
    vocab_size=32000,
    n_layers=12,
    dim=768,
    max_seq_len=512,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


print(f"Setting random seed to {train_args.seed}...")
set_seed(train_args.seed)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.bfloat16)

os.makedirs(train_args.out_dir, exist_ok=True)
csv_log_path = os.path.join(train_args.out_dir, "training_log.csv")

# =========================
# 2. Data Loader
# =========================
train_bin_path = "data/tinystories/train.bin"

print(f"Initializing Async DataLoader from {train_bin_path}...")
train_loader = DataPrefetcher(
    bin_path=train_bin_path,
    batch_size=train_args.batch_size,
    seq_len=model_args.max_seq_len,
    device=device,
)


# =========================
# 3. LR Scheduler
# =========================
def get_lr(step):
    if step < train_args.warmup_steps:
        return train_args.learning_rate * (step + 1) / train_args.warmup_steps

    if step > train_args.max_steps:
        return train_args.min_lr

    decay_ratio = (step - train_args.warmup_steps) / (
        train_args.max_steps - train_args.warmup_steps
    )

    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return train_args.min_lr + coeff * (train_args.learning_rate - train_args.min_lr)


# =========================
# 4. Model + Optimizer
# =========================
print("Initializing model...")
model = Transformer(model_args).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=train_args.learning_rate,
    weight_decay=train_args.weight_decay,
    fused=True,
)


# =========================
# 5. Checkpoint Helpers
# =========================
def save_checkpoint(path, model, optimizer, step, loss=None):
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    checkpoint = {
        "step": step,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        # RNG states (CRITICAL for correct resume)
        "torch_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "numpy_rng_state": np.random.get_state(),
    }

    torch.save(checkpoint, path)
    print(f"✅ Saved checkpoint → {path}")


def load_checkpoint(path, model, optimizer, device):
    print(f"🔄 Loading checkpoint → {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    state = checkpoint["torch_rng_state"]

    if not isinstance(state, torch.Tensor):
        state = torch.tensor(state)

    torch.random.set_rng_state(state.to(torch.uint8).cpu())

    # -------- CUDA RNG --------
    if torch.cuda.is_available() and checkpoint["cuda_rng_state"] is not None:
        cuda_states = []
        for s in checkpoint["cuda_rng_state"]:
            if not isinstance(s, torch.Tensor):
                s = torch.tensor(s)
            cuda_states.append(s.to(torch.uint8).cpu())

        torch.cuda.set_rng_state_all(cuda_states)

    # -------- NumPy RNG --------
    np.random.set_state(checkpoint["numpy_rng_state"])

    start_step = checkpoint["step"] + 1

    print(f"✅ Resumed from step {checkpoint['step']}")

    return start_step


# =========================
# 6. Resume Logic
# =========================
start_step = 0

if train_args.resume_from_checkpoint:
    start_step = load_checkpoint(
        train_args.resume_from_checkpoint,
        model,
        optimizer,
        device,
    )
else:
    with open(csv_log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "lr", "step_time_sec", "tokens_per_sec"])

# =========================
# 7. Training Loop
# =========================
print("Starting training...")
model.train()

tokens_per_step = (
    train_args.batch_size * train_args.gradient_accum_steps * model_args.max_seq_len
)

t0 = time.perf_counter()

# first batch
X, Y = train_loader.next()

for step in range(start_step, train_args.max_steps):

    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)
    loss_accum = 0.0

    for micro_step in range(train_args.gradient_accum_steps):
        logits, loss = model(X, targets=Y)

        loss = loss / train_args.gradient_accum_steps
        loss_accum += loss.detach().item()

        loss.backward()

        # async next batch
        X, Y = train_loader.next()

    torch.nn.utils.clip_grad_norm_(model.parameters(), train_args.grad_clip)
    optimizer.step()

    torch.cuda.synchronize()
    t1 = time.perf_counter()

    dt = t1 - t0
    t0 = t1

    tps = tokens_per_step / dt

    # =========================
    # Logging
    # =========================
    if step % train_args.logging_steps == 0 or step == train_args.max_steps - 1:
        print(
            f"Step {step:5d} | Loss: {loss_accum:.4f} | LR: {lr:.4e} | Time: {dt:.2f}s | TPS: {tps:.0f}"
        )

        with open(csv_log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [step, f"{loss_accum:.4f}", f"{lr:.4e}", f"{dt:.2f}", f"{tps:.0f}"]
            )

    # =========================
    # Checkpoint
    # =========================
    if step > 0 and step % train_args.save_steps == 0:
        checkpoint_path = os.path.join(train_args.out_dir, f"step_{step}.pt")

        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            step,
            loss_accum,
        )
