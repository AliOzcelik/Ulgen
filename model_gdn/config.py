from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    
    # --- vocabulary (Turkish Unigram tokenizer: tokenizers/turkish-unigram-64k) ---
    vocab_size: int = 64000
    unk_id: int = 0
    bos_id: int = 1        # <s>
    eos_id: int = 2        # </s>
    pad_id: int = 3        # <pad>
    
    
    # --- transformer trunk ---
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    

    # --- Multi-head Latent Attention (MLA) head split ---
    d_nope: int = 64       # content head dim (no RoPE, can be absorbed)
    d_rope: int = 32       # RoPE-carrying head dim (must be even)
    d_v: int = 64          # value head dim
    kv_lora_rank: int = 256    # width of the cached KV latent
    q_lora_rank: int | None = 384  # query compression width (None = skip)
    rope_scaling_factor: float = 1.0   # 1.0 = plain RoPE; e.g. 4.0 = 4x context via YaRN

    # --- SwiGLU feed-forward ---
    d_ff: int = 2048       # ~ 8/3 * d_model

    # --- v2 changes (Qwen3.8-Next); set to "none" / False for the plain baseline ---
    attn_gate: str = "elementwise"   # sigmoid gate on the attention output: "none" | "headwise" | "elementwise"
    zero_centered_norm: bool = True  # RMSNorm gain stored as w, applied as (1 + w), w starts at 0

    # --- Gated DeltaNet hybrid (Qwen3.8-Next §2.1.1) ---
    full_attn_every: int = 4   # every 4th layer is MLA, the rest GDN; 1 = all MLA (the v2 model)
    gdn_heads: int = 6         # GDN heads; state per head is gdn_head_dim x gdn_head_dim
    gdn_head_dim: int = 128    # q/k/v head dim (fla kernels support up to 256)
    gdn_conv_size: int = 4     # short causal depthwise conv on q/k/v

    # --- positional / sequence ---
    max_seq_len: int = 1024
    rope_theta: float = 10000.0

    # --- misc ---
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        assert self.d_rope % 2 == 0, "d_rope must be even (RoPE rotates pairs)"
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        assert self.attn_gate in ("none", "headwise", "elementwise"), self.attn_gate
        assert 1 <= self.full_attn_every <= self.n_layers, "need at least one MLA layer (it tracks positions)"

    @property
    def q_head_dim(self) -> int:
        """Full per-head query/key width = content part + RoPE part."""
        return self.d_nope + self.d_rope