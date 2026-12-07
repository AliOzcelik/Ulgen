"""The gated delta rule (Yang et al., 2024): the recurrence inside a Gated DeltaNet layer.

Per head, a fixed-size state S [dk, dv] is updated token by token:

    S_t = a_t * (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T      (Qwen3.8-Next Eq. 5)
    y_t = S_t^T (q_t / sqrt(dk))

a_t = exp(g_t) in (0, 1) is the decay (how long old memories live), b_t in (0, 1) the
write strength. The delta term first reads what S already stores under k_t and writes
only the error, so a repeated key overwrites its old value instead of piling up.

Three implementations of the same math. All take q, k [B, T, H, dk], v [B, T, H, dv],
g (= log a), beta [B, T, H], with q and k already L2-normalized, and return
(y [B, T, H, dv], final state [B, H, dk, dv]):

  recurrent_gated_delta_rule  token-by-token loop: the reference, and single-token decoding
  chunk_gated_delta_rule      chunked (WY form), pure PyTorch: training on MPS / CPU
  fla_chunk                   flash-linear-attention's Triton kernel: CUDA only, much faster

gated_delta_rule() picks one: fla on CUDA when installed, otherwise the loop for a few
tokens and the chunked version for longer inputs.
"""
import torch
import torch.nn.functional as F

try:                                    # pip install flash-linear-attention (CUDA only)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk
except ImportError:
    fla_chunk = None


def recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=None):
    dtype = v.dtype
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    B, T, H, dk = k.shape
    q = q * dk ** -0.5
    S = q.new_zeros(B, H, dk, v.shape[-1]) if initial_state is None else initial_state.float()
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]                       # decay:  a_t S
        k_t = k[:, t]                                                # [B, H, dk]
        error = v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k_t)      # v_t minus what S recalls for k_t
        S = S + torch.einsum("bhk,bhv->bhkv", k_t * beta[:, t, :, None], error)
        out.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))        # y_t = S_t^T q_t
    return torch.stack(out, dim=1).to(dtype), S


def unit_lower_inverse(A):
    """(I + A)^-1 for strictly lower-triangular A [..., C, C].

    A is nilpotent (A^C = 0), so (I + A)^-1 = sum_k (-A)^k = (I + N)(I + N^2)(I + N^4)...
    with N = -A: log2(C) matmuls instead of a C-step forward substitution.
    """
    C = A.shape[-1]
    eye = torch.eye(C, device=A.device, dtype=A.dtype)
    N = -A
    inv, p = eye + N, 2
    while p < C:
        N = N @ N
        inv = inv @ (eye + N)
        p *= 2
    return inv


def chunk_gated_delta_rule(q, k, v, g, beta, initial_state=None, chunk_size=64):
    """Same result as the recurrent loop, but processes chunk_size tokens at once.

    Inside a chunk, with S0 the state entering it and gamma_t the cumulative log decay
    from the chunk start through t (Gamma_t = exp(gamma_t)), the state at t is
        S_t = Gamma_t S0 + sum_{s<=t} (Gamma_t / Gamma_s) k_s u_s^T
    where the "pseudo-values" u solve a unit lower-triangular system:
        (I + A) U = V*b - (b * Gamma * K) S0,   A[t, s] = b_t (Gamma_t / Gamma_s) k_t.k_s  (s < t)
    Only the loop over chunks is sequential; everything inside a chunk is matmuls.
    """
    dtype = v.dtype
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    C = chunk_size
    pad = (-T) % C            # pad with k = v = 0, beta = 0, g = 0: no writes, no decay
    q, k, v = (F.pad(x.float().transpose(1, 2), (0, 0, 0, pad)) for x in (q, k, v))  # [B, H, T', d]
    g, beta = (F.pad(x.float().transpose(1, 2), (0, pad)) for x in (g, beta))        # [B, H, T']
    q = q * dk ** -0.5
    n = (T + pad) // C
    q, k, v = (x.reshape(B, H, n, C, -1) for x in (q, k, v))
    g, beta = g.reshape(B, H, n, C).cumsum(-1), beta.reshape(B, H, n, C)              # g is now gamma

    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    # decay[t, s] = Gamma_t / Gamma_s for s <= t, 0 above the diagonal (masked before exp: no inf)
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(~causal, float("-inf")).exp()
    k_beta = k * beta[..., None]
    A = (k_beta @ k.transpose(-1, -2) * decay).tril(-1)                              # strictly lower
    T_inv = unit_lower_inverse(A)
    w = T_inv @ (k_beta * g.exp()[..., None])        # U = u - w S0
    u = T_inv @ (v * beta[..., None])

    S = q.new_zeros(B, H, dk, dv) if initial_state is None else initial_state.float()
    out = []
    for i in range(n):
        q_i, k_i, g_i = q[:, :, i], k[:, :, i], g[:, :, i]
        u_i = u[:, :, i] - w[:, :, i] @ S                                  # pseudo-values given S0
        intra = (q_i @ k_i.transpose(-1, -2) * decay[:, :, i]) @ u_i      # this chunk's own writes
        inter = (q_i * g_i.exp()[..., None]) @ S                           # the decayed incoming state
        out.append(inter + intra)
        g_last = g_i[..., -1]                                              # log decay over the chunk
        S = S * g_last.exp()[..., None, None] \
            + (k_i * (g_last[..., None] - g_i).exp()[..., None]).transpose(-1, -2) @ u_i
    y = torch.stack(out, dim=2).reshape(B, H, n * C, dv)[:, :, :T]
    return y.transpose(1, 2).to(dtype), S


def gated_delta_rule(q, k, v, g, beta, initial_state=None):
    if fla_chunk is not None and q.is_cuda:
        # fla expects [B, T, H, d] (not head-first) and returns the state as [B, H, dk, dv].
        # Its kernels need q, k, v and beta in one dtype, but under CUDA bf16 autocast
        # F.normalize returns q and k in float32 while v stays bf16: cast to v's dtype.
        dtype = v.dtype
        return fla_chunk(q.to(dtype), k.to(dtype), v, g.float(), beta.to(dtype), scale=q.shape[-1] ** -0.5,
                         initial_state=initial_state, output_final_state=True)
    if q.shape[1] <= 16:
        return recurrent_gated_delta_rule(q, k, v, g, beta, initial_state)
    return chunk_gated_delta_rule(q, k, v, g, beta, initial_state)
