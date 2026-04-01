import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# Files
train_file = "train_out_dir/run2/training_log.csv"
eval_file = "train_out_dir/run2/eval_log.csv"

# Output folder
output_dir = "graphs"
os.makedirs(output_dir, exist_ok=True)

# Load data
train_df = pd.read_csv(train_file)
eval_df = pd.read_csv(eval_file)

# Remove step 0
train_df = train_df[train_df["step"] != 0]

# ---------------------------
# SINGLE IMAGE: 3 PLOTS IN 1 ROW
# ---------------------------
plt.figure(figsize=(18, 5))

# ---------------------------
# (1) Train: Step vs Loss (log)
# ---------------------------
plt.subplot(1, 3, 1)
plt.plot(train_df["step"], train_df["loss"])
plt.yscale("log")

ax = plt.gca()

# Clean tick formatting
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.ticklabel_format(style="plain", axis="y")

# Human-readable ticks
ymin, ymax = train_df["loss"].min(), train_df["loss"].max()
ticks = [1, 2, 3, 5, 10, 20, 30, 50]
ticks = [t for t in ticks if ymin <= t <= ymax]
ax.set_yticks(ticks)

plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Training Loss")

# ---------------------------
# (2) Eval: Step vs Val Loss (log)
# ---------------------------
plt.subplot(1, 3, 2)
plt.plot(eval_df["step"], eval_df["val_loss"])
plt.yscale("log")

ax = plt.gca()
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.ticklabel_format(style="plain", axis="y")

plt.xlabel("Checkpoint")
plt.ylabel("Val Loss")
plt.title("Validation Loss")

# ---------------------------
# (3) Eval: Step vs Perplexity
# ---------------------------
plt.subplot(1, 3, 3)
plt.plot(eval_df["step"], eval_df["perplexity"])

plt.xlabel("Checkpoint")
plt.ylabel("Perplexity")
plt.title("Perplexity")

# ---------------------------
plt.tight_layout()
plt.savefig(f"{output_dir}/combined_plots.png")
plt.close()

print(f"Saved: {output_dir}/combined_plots.png")
