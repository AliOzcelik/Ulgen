"""Run once on a CUDA machine (Colab) after `pip install flash-linear-attention`.

Checks that the fla Triton kernel (used automatically on CUDA) gives the same outputs,
final state and gradients as the PyTorch implementation that was tested on the Mac.
If this fails, the fla API has changed: train with the PyTorch path by uninstalling fla,
or fix the call in gdn_ops.gated_delta_rule.

  python3 check_fla.py
"""
import torch
import torch.nn.functional as F

import gdn_ops

assert torch.cuda.is_available(), "needs a CUDA GPU"
assert gdn_ops.fla_chunk is not None, "pip install flash-linear-attention"
torch.manual_seed(0)
B, T, H, d = 2, 300, 6, 128
for dtype in (torch.float32, torch.bfloat16):
    q = F.normalize(torch.randn(B, T, H, d, device="cuda"), dim=-1).to(dtype).requires_grad_()
    k = F.normalize(torch.randn(B, T, H, d, device="cuda"), dim=-1).to(dtype).requires_grad_()
    v = torch.randn(B, T, H, d, device="cuda", dtype=dtype).requires_grad_()
    g = (-F.softplus(torch.randn(B, T, H, device="cuda")) * 0.3).requires_grad_()
    beta = torch.rand(B, T, H, device="cuda", dtype=dtype).requires_grad_()
    S0 = torch.randn(B, H, d, d, device="cuda")
    inputs = (q, k, v, g, beta)

    y_ref, s_ref = gdn_ops.chunk_gated_delta_rule(*inputs, initial_state=S0)
    y_fla, s_fla = gdn_ops.gated_delta_rule(*inputs, initial_state=S0)       # fla path on CUDA
    w = torch.randn_like(y_ref, dtype=torch.float32)
    g_ref = torch.autograd.grad((y_ref.float() * w).sum() + s_ref.sum(), inputs)
    g_fla = torch.autograd.grad((y_fla.float() * w).sum() + s_fla.float().sum(), inputs)

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    errs = [rel(y_fla, y_ref), rel(s_fla, s_ref)] + [rel(a, b) for a, b in zip(g_fla, g_ref)]
    tol = 1e-3 if dtype == torch.float32 else 3e-2
    print(f"{dtype}: relative error y {errs[0]:.1e} | state {errs[1]:.1e} | grads max {max(errs[2:]):.1e}",
          "OK" if max(errs) < tol else "MISMATCH")
