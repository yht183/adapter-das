# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GDN gated delta-rule recurrence as a HIP kernel (gfx93x).

The serving stack funnels both decode and speculative verification through
fla's ``fused_sigmoid_gating_delta_rule_update``: decode with a single token per
request (T == 1, pool state written back), target_verify with the draft chain
(T = 1 + draft tokens, scratch states written, pool state left alone). The
triton kernel tiles v into 32-column groups and launches one 32-lane group per
(batch, head, tile); at the batch sizes a single-stream or few-stream
deployment actually runs, that leaves most of the 80 CUs idle because each
group runs a chain of dependent loads.

This module carries the same recurrence with one 32-lane group per (row, head,
v) row of the state and the K axis split 8 ways inside the group. The state row
is contiguous in K, so every lane touches exactly one float4 and the only cross-
lane traffic left is two warp-local sums per step.

The two entry points mirror fla's contracts exactly, including the parts that
are easy to get wrong:

* q heads map to v heads as ``hv // (HV // H)``, not ``hv % H``;
* q/k are l2-normalised in fp32 with ``+1e-6``, and ``scale`` multiplies q only,
  after the normalisation, without rounding back to bf16;
* ``beta`` stays in fp32 here (the *packed* decode kernel is the one that rounds
  it through bf16);
* verify step 0 starts from the pool slot (zeros, computed through, when the
  slot is parked at -1), step t > 0 reloads its *parent's* cached scratch row,
  and each step writes its own scratch row.

Selection is opt-in via ``HCU_LINEAR_ATTN_GDN_VERIFY=hip`` and every call is
re-checked against the geometry the kernel was compiled for; anything else
returns ``None`` so the caller keeps the triton kernel.
"""

import logging
import os

import torch

LOG = logging.getLogger("hcu.adapter")

K_DIM = 128
V_DIM = 128
# Rows (batch for decode, sequences for verify) beyond which the triton tile is
# already wide enough and this kernel loses. Measured on gfx936 at K=V=128:
# decode 4.31x / 3.96x / 2.17x at 1 / 4 / 8 rows; verify 3.27x / 1.14x / 0.61x
# at 1 / 4 / 8 sequences (and 0.55x at 32). The verify arm carries the extra
# per-step scratch traffic, so it turns over sooner.
MAX_ROWS_DECODE = 8
MAX_ROWS_VERIFY = 4

_TU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "gdn_recurrent_hip.h"

using namespace hcu_gdn;

torch::Tensor gdn_recurrent_decode(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a,
    torch::Tensor b, torch::Tensor A_log, torch::Tensor dt_bias, double scale,
    torch::Tensor state, torch::Tensor out, torch::Tensor state_indices,
    bool l2norm, int64_t v_blocks) {
  const int rows = (int)q.size(1);
  const int H = (int)q.size(2);
  const int K = (int)q.size(3);
  const int HV = (int)state.size(-3);
  const int V = (int)state.size(-2);
  const int vb = v_blocks > 0 ? (int)v_blocks : (V + kGroups - 1) / kGroups;
  const int dt_bf16 = dt_bias.scalar_type() == at::kBFloat16 ? 1 : 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  delta_rule_decode_kernel<<<rows * HV * vb, kThreads, 0, stream>>>(
      reinterpret_cast<const __hip_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(v.data_ptr()),
      A_log.data_ptr<float>(), dt_bias.data_ptr(), dt_bf16,
      reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(b.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
      state.data_ptr<float>(), state_indices.data_ptr<int>(),
      H, HV, K, V,
      (long long)q.stride(1), (long long)k.stride(1), (long long)v.stride(1),
      (long long)a.stride(-2), (long long)out.stride(1),
      (long long)state.stride(0), (float)scale, l2norm ? 1 : 0, vb);
  return out;
}

torch::Tensor gdn_verify(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a,
    torch::Tensor b, torch::Tensor A_log, torch::Tensor dt_bias, double scale,
    torch::Tensor state, torch::Tensor out, torch::Tensor state_indices,
    torch::Tensor scratch, torch::Tensor scratch_indices,
    torch::Tensor parent, torch::Tensor cu, bool l2norm, bool update_state,
    int64_t v_blocks) {
  const int H = (int)q.size(2);
  const int K = (int)q.size(3);
  const int HV = (int)state.size(-3);
  const int V = (int)state.size(-2);
  const int rows = (int)cu.numel() - 1;
  const int vb = v_blocks > 0 ? (int)v_blocks : (V + kGroups - 1) / kGroups;
  const bool has_scratch = scratch.numel() > 0;
  const int scratch_bf16 =
      has_scratch && scratch.scalar_type() == at::kBFloat16 ? 1 : 0;
  const int escale = scratch_bf16 ? 2 : 4;
  const long long scratch_row =
      has_scratch ? (long long)scratch.stride(0) * escale : 0;
  const long long scratch_step =
      has_scratch ? (long long)scratch.stride(1) * escale : 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  delta_rule_verify_kernel<<<rows * HV * vb, kThreads, 0, stream>>>(
      reinterpret_cast<const __hip_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(v.data_ptr()),
      A_log.data_ptr<float>(), dt_bias.data_ptr(),
      dt_bias.scalar_type() == at::kBFloat16 ? 1 : 0,
      reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(b.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
      state.data_ptr<float>(), state_indices.data_ptr<int>(),
      has_scratch ? scratch.data_ptr() : nullptr,
      scratch_indices.numel() > 0 ? scratch_indices.data_ptr<int>() : nullptr,
      parent.numel() > 0 ? parent.data_ptr<int>() : nullptr,
      cu.data_ptr<int>(),
      H, HV, K, V,
      (long long)q.stride(1), (long long)v.stride(1), (long long)a.stride(-2),
      (long long)out.stride(1), (long long)state.stride(0),
      scratch_row, scratch_step,
      parent.numel() > 0 ? (long long)parent.stride(1) : 0,
      (float)scale, l2norm ? 1 : 0, scratch_bf16, update_state ? 1 : 0, vb);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_recurrent_decode", &gdn_recurrent_decode,
        "GDN decode delta rule (HIP)");
  m.def("gdn_verify", &gdn_verify,
        "GDN speculative-verify delta rule (HIP)");
}
"""

_ARCHES = ("gfx936", "gfx938")
_ARCH = None
_FAILED = None
_EXT = None


def _arch():
    global _ARCH
    if _ARCH is None:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        _ARCH = props.gcnArchName.split(":", 1)[0]
    return _ARCH


def _ext():
    """Build (once) and return the extension, or ``None``."""
    global _EXT, _FAILED
    if _EXT is not None or _FAILED is not None:
        return _EXT
    if _arch() not in _ARCHES:
        _FAILED = f"arch {_arch()} not covered by the kernel"
        return None
    try:
        from torch.utils.cpp_extension import load

        header_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "csrc"
        )
        build_dir = os.path.join(header_dir, "_build")
        os.makedirs(build_dir, exist_ok=True)
        tu = os.path.join(build_dir, "gdn_recurrent_hip_tu.cu")
        with open(tu, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(_TU)
        _EXT = load(
            name="sgl_gdn_recurrent_hip",
            sources=[tu],
            with_cuda=True,
            extra_include_paths=[header_dir],
            extra_cuda_cflags=["-O3", f"--offload-arch={_arch()}"],
            verbose=False,
            build_directory=build_dir,
        )
    except Exception as exc:  # build or load failure: stay on triton
        _FAILED = f"{type(exc).__name__}: {exc}"
        LOG.warning("HCU adapter: GDN HIP kernel unavailable (%s)", _FAILED)
        return None
    return _EXT


def available() -> bool:
    return _ext() is not None


def _gate_dtype(torch, tensor):
    return tensor.dtype == torch.bfloat16


def _row_dense(t, dim):
    """A row is contiguous and the head axis is exactly ``dim`` wide.

    Only the per-row layout has to be dense: target verify hands this kernel
    views into a packed q/k/v buffer, so the token axis is a strided view.
    """
    return t.stride(-1) == 1 and t.stride(-2) == dim


def _gate_heads(p):
    """Geometry shared by decode and verify. Returns a reason, or ``None``."""
    q, k, v = p["q"], p["k"], p["v"]
    if not (torch.is_tensor(q) and q.is_cuda and q.ndim == 4):
        return "q is not a 4-D cuda tensor"
    if q.shape[0] != 1 or q.shape[2] * 2 != v.shape[-2]:
        return f"heads q{tuple(q.shape)} v{tuple(v.shape)}"
    if q.shape[3] != K_DIM or v.shape[-1] != V_DIM:
        return f"head dim {q.shape[3]}/{v.shape[-1]}"
    if k.shape != q.shape or tuple(v.shape[:3]) != (1, q.shape[1], v.shape[-2]):
        return "k/v shape"
    for name, tensor, dim in (("q", q, K_DIM), ("k", k, K_DIM), ("v", v, V_DIM)):
        if tensor.dtype != torch.bfloat16:
            return f"{name} dtype {tensor.dtype}"
        if not _row_dense(tensor, dim):
            return f"{name} stride {tensor.stride()}"
    for name in ("a", "b"):
        gate = p[name]
        if gate.dtype != torch.bfloat16:
            return f"{name} dtype {gate.dtype}"
        if gate.ndim not in (2, 3) or gate.shape[-1] != v.shape[-2]:
            return f"{name} shape {tuple(gate.shape)}"
        if gate.stride(-1) != 1 or gate.stride(-2) < 1:
            return f"{name} stride {gate.stride()}"
    for name in ("A_log", "dt_bias"):
        param = p[name]
        # dt_bias follows the checkpoint (fp32 or bf16); A_log is always fp32.
        allowed = (torch.float32,) if name == "A_log" else (
            torch.float32, torch.bfloat16
        )
        if param.dtype not in allowed or param.numel() != v.shape[-2]:
            return f"{name} {param.dtype} x{param.numel()}"
        if not param.is_contiguous():
            return f"{name} stride {param.stride()}"
    state = p["initial_state_source"]
    if state is None or state.ndim != 4 or state.dtype != torch.float32:
        return "state layout"
    if tuple(state.shape[1:]) != (v.shape[-2], V_DIM, K_DIM):
        return f"state shape {tuple(state.shape)}"
    if not state.is_contiguous():
        return f"state stride {state.stride()}"
    idx = p["initial_state_indices"]
    if idx.dtype != torch.int32:
        return f"state indices {idx.dtype}"
    if p.get("use_qk_l2norm_in_kernel") is not True:
        return "l2norm off"
    if p.get("is_kda", False) is not False or p.get("lower_bound") is not None:
        return "kda contract"
    if p.get("softplus_beta") != 1.0 or p.get("softplus_threshold") != 20.0:
        return "softplus contract"
    if any(p.get(name) not in (None, False) for name in (
        _UNSUPPORTED_FLAGS
    )):
        return "unsupported flag set"
    return None


_UNSUPPORTED_FLAGS = (
    "cache_ring", "match_cutedsl_decode", "replayssm_rawv", "replayssm_rawk",
    "replayssm_g", "replayssm_beta", "cache_replayssm_inputs",
)


def _scale(p):
    scale = p.get("scale")
    return K_DIM**-0.5 if scale is None else float(scale)


_EMPTY_INT32 = {}


def _empty_int32(device):
    """A shared empty int32 tensor, so a None tree table costs no allocation
    inside CUDA graph capture."""
    key = device.index
    tensor = _EMPTY_INT32.get(key)
    if tensor is None:
        tensor = torch.empty(0, dtype=torch.int32, device=device)
        _EMPTY_INT32[key] = tensor
    return tensor


def _out(torch, v, tokens):
    return torch.empty(
        (1, tokens, v.shape[-2], V_DIM), dtype=torch.bfloat16, device=v.device
    )


def _no(why, reason):
    """Decline, recording why when the caller asked for a diagnostic."""
    if why is not None:
        why.append(reason)
    return None


def decode(p, torch, why=None):
    """T == 1 decode. Returns the bf16 ``[1, B, HV, V]`` output or ``None``."""
    reason = _gate_heads(p)
    if reason is not None:
        return _no(why, reason)
    q, v = p["q"], p["v"]
    rows = q.shape[1]
    if rows <= 0 or rows > MAX_ROWS_DECODE:
        return _no(why, f"rows {rows} outside 1..{MAX_ROWS_DECODE}")
    cu = p.get("cu_seqlens")
    if cu is not None and (cu.dtype != torch.int32 or cu.numel() != rows + 1):
        return _no(why, f"cu_seqlens {cu.dtype} x{cu.numel()}")
    ext = _ext()
    if ext is None:
        return _no(why, "extension unavailable")
    out = _out(torch, v, rows)
    return ext.gdn_recurrent_decode(
        q, p["k"], v, p["a"], p["b"], p["A_log"], p["dt_bias"], _scale(p),
        p["initial_state_source"], out, p["initial_state_indices"], True, 0,
    )


def verify(p, torch, why=None):
    """Speculative verify. Returns the bf16 ``[1, tokens, HV, V]`` output or
    ``None``."""
    if p.get("disable_state_update") is not True:
        return _no(why, "state update not disabled")
    steps = p.get("cache_steps")
    if not isinstance(steps, int) or steps <= 0:
        return _no(why, f"cache_steps {steps!r}")
    scratch = p.get("intermediate_states_buffer")
    if scratch is None or scratch.ndim != 5 or scratch.dtype not in (
        torch.float32, torch.bfloat16
    ):
        return _no(why, "scratch layout")
    scale = p.get("scale")
    if scale is not None and float(scale) != K_DIM**-0.5:
        return _no(why, f"scale {scale}")
    reason = _gate_heads(p)
    if reason is not None:
        return _no(why, reason)
    q, v = p["q"], p["v"]
    cu = p.get("cu_seqlens")
    if cu is None or cu.dtype != torch.int32:
        return _no(why, "cu_seqlens")
    rows = cu.numel() - 1
    if rows <= 0 or rows > MAX_ROWS_VERIFY:
        return _no(why, f"rows {rows} outside 1..{MAX_ROWS_VERIFY}")
    if q.shape[1] != rows * steps:
        return _no(why, f"tokens {q.shape[1]} != {rows}*{steps}")
    if tuple(scratch.shape[1:]) != (steps, v.shape[-2], V_DIM, K_DIM):
        return _no(why, f"scratch shape {tuple(scratch.shape)}")
    # The kernel walks the [HV, V, K] block of a scratch row densely.
    if scratch.stride(-1) != 1 or scratch.stride(-2) != K_DIM or (
        scratch.stride(-3) != V_DIM * K_DIM
    ):
        return _no(why, f"scratch stride {scratch.stride()}")
    s_idx = p.get("intermediate_state_indices")
    parent = p.get("retrieve_parent_token")
    if s_idx is None or s_idx.dtype != torch.int32 or s_idx.numel() < rows:
        return _no(why, "intermediate_state_indices")
    # The tree table is optional: the served EAGLE contract passes None and the
    # reference then carries the state forward along a linear chain, which is
    # what the kernel does when it has no parent rows to reload.
    if parent is None:
        parent = _empty_int32(q.device)
    elif parent.dtype != torch.int32 or parent.ndim != 2:
        return _no(why, "retrieve_parent_token")
    if parent.numel() and (parent.shape[0] < rows or parent.shape[1] < steps):
        return _no(why, f"parent shape {tuple(parent.shape)}")
    ext = _ext()
    if ext is None:
        return _no(why, "extension unavailable")
    out = _out(torch, v, q.shape[1])
    return ext.gdn_verify(
        q, p["k"], v, p["a"], p["b"], p["A_log"], p["dt_bias"], _scale(p),
        p["initial_state_source"], out, p["initial_state_indices"], scratch,
        s_idx, parent, cu, True, False, 0,
    )


def dispatch(p, torch, why=None):
    """The applicable entry point for a fla update call, or ``None``."""
    if p.get("disable_state_update") is True:
        return verify(p, torch, why)
    return decode(p, torch, why)
