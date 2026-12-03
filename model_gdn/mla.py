import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from gdn_ops import gated_delta_rule

cfg = ModelConfig()


class RMSNorm(nn.Module):
    """RMSNorm. With cfg.zero_centered_norm (Qwen3-Next / Qwen3.8-Next) the gain is stored
    as w and applied as (1 + w), w starting at 0: the effective gain still starts at 1, but
    weight decay now pulls it back toward 1 instead of toward 0, which stops norm gains from
    growing without bound. train.py weight-decays these w for that reason."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.zero_centered = cfg.zero_centered_norm
        init = torch.zeros if self.zero_centered else torch.ones
        self.weight = nn.Parameter(init(d_model))  # gain g = weight (or 1 + weight)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # rsqrt(mean(x^2)) = 1 / sqrt(mean(x^2)); keepdim so it broadcasts back.
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize in fp32 regardless of input dtype, then restore dtype.
        out = self._norm(x.float()).type_as(x)
        return out * (1.0 + self.weight if self.zero_centered else self.weight)



class SwiGLU(nn.Module):
    
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)  # -> gated branch
        self.W_up = nn.Linear(d_model, d_ff, bias=False)    # -> value branch
        self.W_down = nn.Linear(d_ff, d_model, bias=False)  # back to model dim

    def forward(self, x):
        gated = F.silu(self.W_gate(x)) * self.W_up(x)  # [B, T, d_ff]
        return self.W_down(gated)                      # [B, T, d_model]
    
    # self.dropout = nn.Dropout(dropout)
    # self.dropout(self.w_down(gated))
    

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(..., [a | b]) -> (..., [-b | a]); the 90-degree partner for each pair."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RoPE(nn.Module):
    def __init__(self, d_rope: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        assert d_rope % 2 == 0, "d_rope must be even"
        self.d_rope = d_rope

        # inv_freq: [d_rope/2] - the per-pair angular velocities.
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_rope, 2).float() / d_rope))
        # angles[p, i] = p * inv_freq[i]  ->  [max_seq_len, d_rope/2]
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        # Duplicate so cos/sin line up with the [first-half | second-half] split.
        emb = torch.cat((angles, angles), dim=-1)  # [max_seq_len, d_rope]

        # Precomputed tables; not saved in checkpoints (recomputable, persistent=False).
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """Rotate x [B, T, H, d_rope] by its positions.

        positions: optional LongTensor [T] of absolute position ids (defaults to 0..T-1). 
        Pass explicit ids when generating with a KV cache so a single-token step (T=1) still rotates by its true position.
        """
        assert x.shape[-1] == self.d_rope, (x.shape, self.d_rope)
        T = x.shape[1]
        idx = torch.arange(T, device=x.device) if positions is None else positions

        # [T, d_rope] -> [1, T, 1, d_rope] to broadcast over batch and heads.
        cos = self.cos[idx].to(x.device)[None, :, None, :]
        sin = self.sin[idx].to(x.device)[None, :, None, :]

        # Compute the rotation in fp32 for stability at large positions, then cast back.
        xf = x.float()
        out = xf * cos + rotate_half(xf) * sin
        return out.type_as(x)


# ------------------------------- YaRN --------------------------------------
# Context-length extension for RoPE (Peng et al., 2023). Used by DeepSeek-V2/V3,
# Qwen, etc. Two independent mechanisms:
#   (1) NTK-by-parts frequency interpolation  -> lives entirely in the freq table
#   (2) attention temperature `mscale`         -> MLA folds it into softmax scale
# You TRAIN at `original_max_seq_len`, then swap RoPE -> YaRNRoPE(scaling_factor=s)
# to run at s x that length without retraining the local relative-position signal.

def _yarn_correction_dim(num_rotations: float, d_rope: int, base: float,
                         orig_max_seq_len: int) -> float:
    """Fractional freq-index whose wavelength makes `num_rotations` full turns
    over the original context. More rotations (higher freq) -> lower index."""
    return (d_rope * math.log(orig_max_seq_len / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def _yarn_correction_range(beta_fast: float, beta_slow: float, d_rope: int,
                           base: float, orig_max_seq_len: int) -> tuple[int, int]:
    low = math.floor(_yarn_correction_dim(beta_fast, d_rope, base, orig_max_seq_len))
    high = math.ceil(_yarn_correction_dim(beta_slow, d_rope, base, orig_max_seq_len))
    return max(low, 0), min(high, d_rope // 2 - 1)


def _yarn_linear_ramp(low: float, high: float, size: int) -> torch.Tensor:
    """0 below `low`, 1 above `high`, linear in between -> the interpolation weight."""
    if low == high:
        high += 0.001  # guard against div-by-zero
    ramp = (torch.arange(size, dtype=torch.float32) - low) / (high - low)
    return ramp.clamp(0.0, 1.0)


def yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    """Per-vector attention temperature factor. 1.0 when not extending."""
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class YaRNRoPE(RoPE):


    def __init__(self, d_rope: int, original_max_seq_len: int, scaling_factor: float, theta: float = 10000.0, beta_fast: float = 32, beta_slow: float = 1):
        nn.Module.__init__(self)  # NOTE: skip RoPE.__init__ (it builds *vanilla* freqs)
        assert d_rope % 2 == 0, "d_rope must be even"
        self.d_rope = d_rope
        s = float(scaling_factor)
        extended_len = int(round(original_max_seq_len * s))

        # per-pair base frequencies (identical to vanilla RoPE's inv_freq)
        pos_freqs = theta ** (torch.arange(0, d_rope, 2).float() / d_rope)
        inv_freq_extrap = 1.0 / pos_freqs          # keep  (high-freq / local dims)
        inv_freq_interp = 1.0 / (s * pos_freqs)    # scale (low-freq / global dims)

        low, high = _yarn_correction_range(beta_fast, beta_slow, d_rope, theta, original_max_seq_len)
        interp_w = _yarn_linear_ramp(low, high, d_rope // 2)  # 0 -> keep, 1 -> interpolate
        inv_freq = inv_freq_extrap * (1.0 - interp_w) + inv_freq_interp * interp_w

        angles = torch.outer(torch.arange(extended_len).float(), inv_freq)
        emb = torch.cat((angles, angles), dim=-1)  # [extended_len, d_rope]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

        self.scaling_factor = s
        self.mscale = yarn_mscale(s)               # per-vector temperature
        self.attention_scale = self.mscale ** 2    # multiply MLA's softmax scale by this





class MultiheadLatentAttention(nn.Module):
    
    def __init__(self, rope: RoPE | None = None):
        super().__init__()
        
        self.H = cfg.n_heads
        self.d_nope = cfg.d_nope
        self.d_rope = cfg.d_rope
        self.d_v = cfg.d_v

        # Query path
        self.W_DQ = nn.Linear(cfg.d_model, cfg.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.norm_eps)   # norm the latent
        q_in = cfg.q_lora_rank

        self.W_UQ = nn.Linear(q_in, self.H * self.d_nope, bias=False)   # content queries
        self.W_QR = nn.Linear(q_in, self.H * self.d_rope, bias=False)   # rope    queries
        
        # Key - Value path
        self.W_DKV = nn.Linear(cfg.d_model, cfg.kv_lora_rank, bias=False)
        self.W_KR = nn.Linear(cfg.d_model, self.d_rope, bias=False) # ONE shared rope key
        self.W_UK = nn.Linear(cfg.kv_lora_rank, self.H * self.d_nope, bias=False)
        self.W_UV = nn.Linear(cfg.kv_lora_rank, self.H * self.d_v, bias=False) 
        self.kv_norm = RMSNorm(cfg.kv_lora_rank, eps=cfg.norm_eps)
        
        # Output gate (Qwen3.8-Next: sigmoid gates beat SiLU/tanh everywhere they tried them):
        # o = W_O[ sigmoid(W_G x) * attn_out ], gate predicted from the block input x.
        # "elementwise" = one gate per head channel (H*d_v), "headwise" = one scalar per head (H).
        self.gate = cfg.attn_gate
        if self.gate != "none":
            n_gates = self.H * self.d_v if self.gate == "elementwise" else self.H
            self.W_G = nn.Linear(cfg.d_model, n_gates, bias=False)

        # Output
        self.W_O = nn.Linear(self.H * self.d_v, cfg.d_model, bias=False)
        
        # positions + scale + dropout
        # Share ONE rope across all layers if given; else build a plain RoPE.
        self.rope = rope if rope is not None else RoPE(cfg.d_rope, cfg.max_seq_len, cfg.rope_theta)
        self.scale = cfg.q_head_dim ** -0.5 * getattr(self.rope, "attention_scale", 1.0)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        
    def forward(self, x, positions=None, attn_mask=None, cache=None):
        """x: [B, T, d_model]. cache (inference only): this layer's dict from UlgenLLM.new_kv_cache().
        It stores the compressed latent c_kv [B, S, kv_lora_rank] and the rotated shared key
        k_rope [B, S, 1, d_rope] - NOT the full per-head K/V - and grows by T every call."""
        B, T = x.shape[0], x.shape[1]
        past = cache["c_kv"].shape[1] if cache else 0             # tokens already in the cache
        if positions is None:                                     # new tokens continue after the cached ones
            positions = torch.arange(past, past + T, device=x.device)
        
        # Queries: [B, T, d_model] -> [B, T, H, d_nope/d_rope]
        context_q = self.W_DQ(x)
        context_q = self.q_norm(context_q)
        q_nope = self.W_UQ(context_q).view(B, T, self.H, self.d_nope)
        q_rope = self.W_QR(context_q).view(B, T, self.H, self.d_rope)        
        q_rope = self.rope(q_rope, positions) # rotate rope-slice ONLY
        
        
        # Keys + Values: [B, T, d_model] -> [B, T, kv_lora_rank] latent + [B, T, 1, d_rope] shared rope key
        context_kv = self.W_DKV(x)
        context_kv = self.kv_norm(context_kv)
        k_rope = self.W_KR(x).view(B, T, 1, self.d_rope) # <- x, 1 head
        k_rope = self.rope(k_rope, positions)                    # rotate rope-slice ONLY
        
        # KV cache: append the new latents to the cached ones -> S = past + T keys
        if cache is not None:
            if past:
                context_kv = torch.cat([cache["c_kv"], context_kv], dim=1)
                k_rope = torch.cat([cache["k_rope"], k_rope], dim=1)
            cache["c_kv"], cache["k_rope"] = context_kv, k_rope
        S = context_kv.shape[1]
        
        # up-project the latent: [B, S, kv_lora_rank] -> [B, S, H, d_nope/d_v]
        k_nope = self.W_UK(context_kv).view(B, S, self.H, self.d_nope)
        
        # assemble full heads: [content | rope] 
        v = self.W_UV(context_kv).view(B, S, self.H, self.d_v)
        q = torch.cat((q_nope, q_rope), dim=-1)  # [B, T, self.H, self.d_nope + self.d_rope]
        k = torch.cat([k_nope, k_rope.expand(-1, -1, self.H, -1)], dim=-1)   # [B, S, self.H, self.d_nope + self.d_rope]
        
        v = v.transpose(1, 2)  # [B, H, S, self.d_v]
        q = q.transpose(1, 2)  # [B, H, T, self.d_nope + self.d_rope]
        k = k.transpose(1, 2)  # [B, H, S, self.d_nope + self.d_rope]
        
        # scaled dot-product attention
        attention_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, S]
        
        # causal mask: new query i sits at position past + i, so it must not see key j > past + i
        full = torch.full((T, S), float("-inf"), device=x.device, dtype=attention_scores.dtype)
        causal = torch.triu(full, diagonal=past + 1)
        
        attention_scores = attention_scores + causal
        
        if attn_mask is not None:                                # optional additive padding mask
            attention_scores = attention_scores + attn_mask
        
        attention = torch.softmax(attention_scores.float(), dim=-1).type_as(q)
        attention = self.attn_dropout(attention)
        
        output = torch.matmul(attention, v)  # [B, H, T, d_v]
        output = output.transpose(1, 2)      # [B, T, H, d_v]
        if self.gate != "none":
            # [B, T, H, d_v] (elementwise) or [B, T, H, 1] (headwise, broadcast over d_v)
            gate = torch.sigmoid(self.W_G(x)).view(B, T, self.H, -1)
            output = output * gate
        output = output.reshape(B, T, self.H * self.d_v)             # [B,T,H*d_v]
        output = self.W_O(output)                                       # [B,T,d_model]
        
        return output                                  
        
        




class GatedDeltaNet(nn.Module):
    """Gated DeltaNet token mixer, as parameterized in Qwen3.8-Next (Eqs. 6-11).

    Instead of attending over every past token, each head keeps a fixed-size memory
    S [dk, dv] (see gdn_ops.py): cost is linear in sequence length and the decode cache
    is constant-size. Path:
        q, k = L2Norm(SiLU(ShortConv(W x)))      v = SiLU(ShortConv(W_v x))
        beta = sigmoid(W_beta x)                 a = exp(-exp(A) * softplus(W_a x + dt_bias))
        y    = gated delta rule over the sequence
        out  = W_O[ sigmoid(W_z x) * RMSNorm(y) ]   (sigmoid output gate, per-head RMSNorm)
    No positional encoding: the recurrence and the short conv already know token order.
    Cache (generation): "conv" = the last conv_size-1 inputs, "S" = the recurrent state.
    """

    def __init__(self):
        super().__init__()
        self.H, self.dk, self.dv = cfg.gdn_heads, cfg.gdn_head_dim, cfg.gdn_head_dim
        key_dim, value_dim = self.H * self.dk, self.H * self.dv
        self.splits = (key_dim, key_dim, value_dim)
        self.W_q = nn.Linear(cfg.d_model, key_dim, bias=False)
        self.W_k = nn.Linear(cfg.d_model, key_dim, bias=False)
        self.W_v = nn.Linear(cfg.d_model, value_dim, bias=False)
        channels = sum(self.splits)          # depthwise: every channel has its own little filter
        self.conv = nn.Conv1d(channels, channels, cfg.gdn_conv_size, groups=channels, bias=False)

        self.W_beta = nn.Linear(cfg.d_model, self.H, bias=False)   # write strength
        self.W_a = nn.Linear(cfg.d_model, self.H, bias=False)      # decay, input-dependent part
        # Decay init as in Mamba2 / fla: A in [1, 16], step dt log-uniform in [1e-3, 1e-1].
        self.A_log = nn.Parameter(torch.empty(self.H).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus

        self.W_z = nn.Linear(cfg.d_model, value_dim, bias=False)   # output gate
        self.o_norm = RMSNorm(self.dv, cfg.norm_eps)               # per-head norm of y
        self.W_O = nn.Linear(value_dim, cfg.d_model, bias=False)

    def forward(self, x, positions=None, attn_mask=None, cache=None):
        B, T, _ = x.shape
        qkv = torch.cat([self.W_q(x), self.W_k(x), self.W_v(x)], dim=-1).transpose(1, 2)  # [B, C, T]

        # causal short conv: left context = the cached last inputs, or zeros at the start
        past = cache.get("conv") if cache is not None else None
        if past is None:
            past = qkv.new_zeros(B, qkv.shape[1], self.conv.kernel_size[0] - 1)
        qkv = torch.cat([past, qkv], dim=-1)
        if cache is not None:
            cache["conv"] = qkv[..., -past.shape[-1]:]
        q, k, v = F.silu(self.conv(qkv)).transpose(1, 2).split(self.splits, dim=-1)  # each [B, T, *]

        q = F.normalize(q.reshape(B, T, self.H, self.dk), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape(B, T, self.H, self.dk), dim=-1, eps=1e-6)
        v = v.reshape(B, T, self.H, self.dv)
        beta = torch.sigmoid(self.W_beta(x))                                         # [B, T, H]
        g = -self.A_log.exp() * F.softplus(self.W_a(x).float() + self.dt_bias)       # log a, <= 0

        y, state = gated_delta_rule(q, k, v, g, beta,
                                    initial_state=cache.get("S") if cache is not None else None)
        if cache is not None:
            cache["S"] = state

        y = self.o_norm(y) * torch.sigmoid(self.W_z(x)).view(B, T, self.H, self.dv)
        return self.W_O(y.reshape(B, T, self.H * self.dv))


class DecoderBlock(nn.Module):

    def __init__(self, rope: RoPE | None = None, layer_idx: int = 0):
        super().__init__()
        # 3 GDN : 1 MLA (full_attn_every=4): layers 3, 7, 11 are attention, the rest GDN.
        self.is_attention = (layer_idx + 1) % cfg.full_attn_every == 0
        if self.is_attention:
            self.mla = MultiheadLatentAttention(rope=rope)
        else:
            self.gdn = GatedDeltaNet()
        self.attention_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)    # block pre-norm #2
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, positions=None, attention_mask=None, cache=None):
        # residual stream stays un-normalized; only the sublayer input is normed
        mixer = self.mla if self.is_attention else self.gdn
        x = x + self.dropout(mixer(self.attention_norm(x), positions, attention_mask, cache)) # Pre-norm #1
        x = x + self.dropout(self.ffn(self.ffn_norm(x))) # Residual connections
        return x
    
    

class UlgenLLM(nn.Module):
    
    def __init__(self, rope: RoPE | None = None):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        
        if cfg.rope_scaling_factor > 1.0:
            self.rope = YaRNRoPE(cfg.d_rope, 
                                 original_max_seq_len=cfg.max_seq_len,
                                 scaling_factor=cfg.rope_scaling_factor, 
                                 theta=cfg.rope_theta)
        else:
            self.rope = RoPE(cfg.d_rope, cfg.max_seq_len, cfg.rope_theta)
        
        self.blocks = nn.ModuleList([DecoderBlock(rope=self.rope, layer_idx=i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight         # weight tying
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            
            
    def new_kv_cache(self):
        """Empty cache for generation: one dict per layer, filled by MLA (latent KV) or GDN (state)."""
        return [{} for _ in self.blocks]

    def cache_len(self, cache):
        """Tokens held in the cache, read from the first MLA layer (GDN state has no length)."""
        i = next(i for i, b in enumerate(self.blocks) if b.is_attention)
        return cache[i]["c_kv"].shape[1] if "c_kv" in cache[i] else 0
    
    def forward(self, idx, targets=None, positions=None, attention_mask=None, cache=None):
        x = self.tok_emb(idx)   # [B, T] -> [B, T, d_model]
        
        for i, block in enumerate(self.blocks):
            x = block(x, positions, attention_mask, None if cache is None else cache[i])
            
        logits = self.lm_head(self.final_norm(x)) # [B, T, V], Final norm is applied before the LM head, not after.
        loss = None
        
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),          # [B*T, V]
                targets.reshape(-1),                          # [B*T]
                ignore_index=cfg.pad_id,                 # don't learn from <pad>
            )
            
        return logits, loss