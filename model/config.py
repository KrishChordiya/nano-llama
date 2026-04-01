from dataclasses import dataclass


@dataclass
class ModelArgs:
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    vocab_size: int = 50304
    multiple_of: int = 256
    norm_eps: float = 1e-5
    max_seq_len: int = 512
    dropout: float = 0.0
    max_batch_size: int = 32


@dataclass
class TrainingArgs:
    seed: int = 1337
    batch_size: int = 8
    gradient_accum_steps: int = 8
    max_steps: int = 15763

    # Learning Rate & Optimizer
    learning_rate: float = 5e-4
    min_lr: float = 5e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # IO & Logging
    logging_steps: int = 100
    save_steps: int = 1000
    out_dir: str = "train_out_dir/run2"

    resume_from_checkpoint: str | None = "train_out_dir/run2/step_9000.pt"
