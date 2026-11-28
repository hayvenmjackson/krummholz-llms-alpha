"""Shared ES weight math (used by merge_v8.py and the vLLM worker extension es_worker.py).

Conventions (one module = one LoRA-targeted linear layer of the checkpoint):
  A: lora_A [r, in]  (FP32, as trained)     B: lora_B [out, r]  (FP32, as trained)     scale = lora_alpha / r
  scale * B @ A = U diag(S) V^T            U [out, r], S [r], V [in, r]  (stored in FP32)

Parent (merged v8):   W_parent = bf16( fp32(W_base) + fp32( scale * (B @ A) ) )
Candidate:            W_cand   = bf16( fp32(W_base) + fp32( scale * (B @ A) + U diag(delta) V^T ) )
                                = W_base + U diag(S + delta) V^T, rounded once to BF16.
The low-rank products are accumulated in FP64 (FP32 x FP32 products are exact in FP64), rounded once to FP32,
added to the BF16 base in FP32 and rounded once to BF16. With delta = 0 the candidate is bit-identical to the
parent because the extra term is an exact zero. Row chunking depends only on the input width, so the merge
script and the worker compute every element with the same kernels and the same order.
"""
import torch

CHUNK_ELEMS = 1 << 25  # FP64 temporary per chunk: 256 MiB


def chunk_rows(in_dim):
    return max(1, CHUNK_ELEMS // int(in_dim))


def lowrank_rows32(B, A, scale, r0, r1, U=None, V=None, delta=None):
    """FP32 update for output rows r0:r1 = fp32( scale*(B@A) [+ (U*delta) @ V^T] ), computed in FP64."""
    d = (B[r0:r1].to(torch.float64) @ A.to(torch.float64)) * float(scale)
    if delta is not None:
        d += (U[r0:r1].to(torch.float64) * delta.to(torch.float64)) @ V.to(torch.float64).T
    return d.to(torch.float32)


def candidate_into(out_bf16, base_bf16, B, A, scale, U=None, V=None, delta=None):
    """Write bf16(fp32(base) + lowrank) into out_bf16 (same shape [out, in]) chunk by chunk, in place.
    All tensors must be on the same CUDA device. out_bf16 may be a view of a vLLM parameter."""
    n_out, n_in = base_bf16.shape
    step = chunk_rows(n_in)
    for r0 in range(0, n_out, step):
        r1 = min(n_out, r0 + step)
        upd = lowrank_rows32(B, A, scale, r0, r1, U, V, delta)
        upd += base_bf16[r0:r1].to(torch.float32)
        out_bf16[r0:r1].copy_(upd.to(torch.bfloat16))
        del upd


def extra_into(out_bf16, base_bf16, U, V, delta):
    """Modules without a LoRA (vision tower, projector): bf16(fp32(base) + fp32((U*delta) @ V^T))."""
    n_out, n_in = base_bf16.shape
    step = chunk_rows(n_in)
    for r0 in range(0, n_out, step):
        r1 = min(n_out, r0 + step)
        d = ((U[r0:r1].to(torch.float64) * delta.to(torch.float64)) @ V.to(torch.float64).T).to(torch.float32)
        d += base_bf16[r0:r1].to(torch.float32)
        out_bf16[r0:r1].copy_(d.to(torch.bfloat16))
        del d


def lora_svd(B, A, scale):
    """Thin SVD of scale*B@A via two QRs, in FP64. Returns U [out,r], S [r], V [in,r] (FP64)."""
    B64 = B.to(torch.float64)
    A64 = A.to(torch.float64)
    Qb, Rb = torch.linalg.qr(B64)
    Qa, Ra = torch.linalg.qr(A64.T)
    M = float(scale) * (Rb @ Ra.T)
    u, s, vh = torch.linalg.svd(M)
    return Qb @ u, s, Qa @ vh.T
