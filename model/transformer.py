import torch
import torch.nn as nn
from torch.nn import functional as F
from model.config import ModelArgs
from model.layers import RMSNorm, apply_rotary_emb, precompute_freqs_cis, FeedForward


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.dim, bias=False)
        self.wk = nn.Linear(args.dim, args.dim, bias=False)
        self.wv = nn.Linear(args.dim, args.dim, bias=False)
        self.wo = nn.Linear(args.dim, args.dim, bias=False)

        # Pre-allocate KV Cache as non-persistent buffers (avoids saving to state_dict)
        self.register_buffer(
            "cache_k",
            torch.zeros(
                (args.max_batch_size, args.max_seq_len, self.n_heads, self.head_dim)
            ),
            persistent=False,
        )
        self.register_buffer(
            "cache_v",
            torch.zeros(
                (args.max_batch_size, args.max_seq_len, self.n_heads, self.head_dim)
            ),
            persistent=False,
        )

    def forward(self, x, freqs_cis, start_pos):
        bsz, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)

        if self.training:
            # During training, we process the whole sequence at once.
            # No caching needed. Just use the current xk and xv.
            keys = xk
            values = xv
        else:
            # During inference, we update and use the KV cache.
            self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
            self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv

            keys = self.cache_k[:bsz, : start_pos + seqlen]
            values = self.cache_v[:bsz, : start_pos + seqlen]

        # SDPA requires shape: (bs, n_heads, seqlen, head_dim)
        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # Use FlashAttention (is_causal required for prompt pre-filling, False for 1-token generation)
        is_causal = seqlen > 1
        output = F.scaled_dot_product_attention(xq, keys, values, is_causal=is_causal)

        # Restore shape
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attention = Attention(args)
        self.feed_forward = FeedForward(args)
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, freqs_cis, start_pos):
        h = x + self.attention(self.attention_norm(x), freqs_cis, start_pos)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers

        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(args) for _ in range(args.n_layers)]
        )
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

        # Weight tying optimization
        self.output.weight = self.tok_embeddings.weight

        # Precompute RoPE frequencies and register as a non-persistent buffer
        freqs_cis = precompute_freqs_cis(args.dim // args.n_heads, args.max_seq_len * 2)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    # Added start_pos parameter to track generation step
    def forward(self, tokens, start_pos=0, targets=None):
        _bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)

        # Slice the precomputed RoPE frequencies based on the current position
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]  # pyright:ignore

        # Notice we dropped the manual mask generation; FlashAttention handles it.
        for layer in self.layers:
            h = layer(h, freqs_cis, start_pos)

        h = self.norm(h)

        if targets is not None:
            logits = self.output(h)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            logits = self.output(h[:, [-1], :])
            loss = None

        return logits, loss
