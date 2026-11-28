"""Public selective state update."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


def _with_head_and_step_axes(tensor):
    """Add omitted head/group and single-step axes as views."""
    if tensor is None:
        return None
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(1)
    return tensor.unsqueeze(1) if tensor.ndim == 3 else tensor


def _normalize(state, x, dt, A, B, C, D, z, dt_bias, out):
    """Expand omitted axes without copying data or changing existing strides."""
    state = state.unsqueeze(1) if state.ndim == 3 else state
    A = A.unsqueeze(0) if A.ndim == 2 else A
    D = D.unsqueeze(0) if D is not None and D.ndim == 1 else D
    dt_bias = (
        dt_bias.unsqueeze(0) if dt_bias is not None and dt_bias.ndim == 1 else dt_bias
    )
    x, dt, B, C, z, out = map(_with_head_and_step_axes, (x, dt, B, C, z, out))
    return state, x, dt, A, B, C, D, z, dt_bias, out


def _validate(
    state,
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    dt_bias,
    out,
    state_batch_indices,
    intermediate_states_buffer,
    cache_steps,
    intermediate_state_indices,
    retrieve_parent_token,
):
    batch, T, nheads, dim = x.shape
    dstate = state.shape[-1]
    ngroups = B.shape[2]

    assert state.dim() == 4 and state.shape[1:] == (
        nheads,
        dim,
        dstate,
    ), f"state must be [slots, {nheads}, {dim}, {dstate}], got {tuple(state.shape)}"
    assert x.shape == (batch, T, nheads, dim)
    assert dt.shape == x.shape, "dt must match x"
    assert A.shape == (
        nheads,
        dim,
        dstate,
    ), f"A must be [{nheads}, {dim}, {dstate}], got {tuple(A.shape)}"
    assert nheads % ngroups == 0, "nheads must be divisible by ngroups"
    assert B.shape == (
        batch,
        T,
        ngroups,
        dstate,
    ), f"B must be [{batch}, {T}, {ngroups}, {dstate}], got {tuple(B.shape)}"
    assert C.shape == B.shape, "C must match B"
    if D is not None:
        assert D.shape == (nheads, dim), f"D must be [{nheads}, {dim}]"
    if z is not None:
        assert z.shape == x.shape, "z must match x"
    if dt_bias is not None:
        assert dt_bias.shape == (
            nheads,
            dim,
        ), f"dt_bias must be [{nheads}, {dim}], got {tuple(dt_bias.shape)}"
    if state_batch_indices is not None:
        assert state_batch_indices.shape == (
            batch,
        ), "state_batch_indices must be [batch]"
    elif state.shape[0] < batch:
        raise ValueError("state must have at least batch slots without a slot map")
    assert out.shape == x.shape, "out must be preallocated with x's shape"

    if retrieve_parent_token is not None:
        if intermediate_states_buffer is None or state_batch_indices is None:
            raise ValueError(
                "retrieve_parent_token requires intermediate_states_buffer "
                "and state_batch_indices"
            )
        if retrieve_parent_token.shape != (batch, T):
            raise ValueError("retrieve_parent_token must have shape [batch, T]")
        for name, indices in (
            ("retrieve_parent_token", retrieve_parent_token),
            ("state_batch_indices", state_batch_indices),
            ("intermediate_state_indices", intermediate_state_indices),
        ):
            if indices is None:
                continue
            if indices.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"{name} must have dtype int32 or int64")
            if indices.device != state.device:
                raise ValueError(f"{name} must be on the same device as state")
        if intermediate_states_buffer.device != state.device:
            raise ValueError(
                "intermediate_states_buffer must be on the same device as state"
            )

    if intermediate_states_buffer is not None:
        assert cache_steps is not None, "cache_steps is required with the pool"
        assert cache_steps >= T, "the pool must hold at least T steps"
        assert intermediate_states_buffer.dim() == 5, (
            "intermediate_states_buffer must be [slots, cache_steps, "
            f"{nheads}, {dim}, {dstate}]"
        )
        assert intermediate_states_buffer.shape[1:] == (
            cache_steps,
            nheads,
            dim,
            dstate,
        ), (
            "intermediate_states_buffer must be [slots, cache_steps, "
            f"{nheads}, {dim}, {dstate}], got "
            f"{tuple(intermediate_states_buffer.shape)}"
        )
        assert intermediate_states_buffer.stride(-1) == 1 and all(
            intermediate_states_buffer.stride(i + 1)
            * intermediate_states_buffer.shape[i + 1]
            == intermediate_states_buffer.stride(i)
            for i in range(4)
        ), "intermediate_states_buffer must be contiguous"
        if intermediate_state_indices is not None:
            assert intermediate_state_indices.shape == (
                batch,
            ), "intermediate_state_indices must be [batch]"


@register_impl(
    "mamba.selective_state_update", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "mamba.selective_state_update", "triton", supported_generations={Generation.ARCH22}
)
def _triton_impl(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
    if retrieve_parent_token is not None:
        # EAGLE tree drafts are out of scope for the Ascend port; the SGLang
        # adapter falls back to its Triton backend for this path.
        raise NotImplementedError(
            "retrieve_parent_token (EAGLE tree drafts) is not supported by the "
            "Ascend Triton implementation; use impl='torch_native' or the "
            "SGLang Triton backend."
        )
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mamba.selective_state_update import (
            selective_state_update,
        )

        _triton_fn = selective_state_update
    return _triton_fn(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        pad_slot_id=pad_slot_id,
        out=out,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        cache_steps=cache_steps,
        intermediate_state_indices=intermediate_state_indices,
    )


@register_impl(
    "mamba.selective_state_update",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _torch_native_impl(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mamba.selective_state_update import (
            selective_state_update,
        )

        _torch_native_fn = selective_state_update
    return _torch_native_fn(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        pad_slot_id=pad_slot_id,
        out=out,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
        intermediate_state_indices=intermediate_state_indices,
    )


@register_operator("mamba.selective_state_update")
def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
    *,
    impl="auto",
):
    """Single- and multi-step selective state update on a persistent slot pool.

    Computes, in FP32 on device, ``s <- s * exp(A * dt) + x * dt * B`` and
    ``out = (s * C).sum(-1) [+ x * D] [* silu(z)]`` per step, updating the
    persistent state in place and writing ``out`` in its own dtype. The state
    pool is addressed through ``state_batch_indices``, or by batch row
    when the map is omitted. A padding or out-of-range state slot starts
    from zero and leaves both pools untouched.

    Args:
        state (Tensor): Floating [slots, nheads, dim, dstate] (or 3-D
            [batch, dim, dstate]) persistent pool, updated in place.
        x (Tensor): Floating [batch, dim], [batch, nheads, dim] or
            [batch, T, nheads, dim] inputs.
        dt (Tensor): Same shape family as x.
        A (Tensor): FP32 [nheads, dim, dstate]; zero-stride expanded views
            are supported and take the scalar fast path.
        B/C (Tensor): [batch, T, ngroups, dstate] (or lower-D forms); heads
            share a group via ``h // (nheads / ngroups)``.
        D (Tensor, optional): [nheads, dim] skip connection.
        z (Tensor, optional): Same shape as x; SiLU gate.
        dt_bias (Tensor, optional): [nheads, dim] added to dt before the
            optional softplus.
        dt_softplus (bool): Apply softplus to dt. Default: False.
        state_batch_indices (Tensor, optional): [batch] slot per row.
        pad_slot_id (int): Slot id marking graph-padding rows. Default: -1.
        out (Tensor): Preallocated output, x's shape, updated in place.
            Default: Required.
        disable_state_update (bool): Keep the persistent state untouched
            (speculative verify). Default: False.
        intermediate_states_buffer (Tensor, optional): [slots, cache_steps,
            nheads, dim, dstate] contiguous pool for per-step snapshots.
        cache_steps (int, optional): Step capacity of the pool; required
            when the pool is given.
        retrieve_parent_token (Tensor, optional): int32/int64 [batch, T]
            parent-step indices for the torch_native tree reference. Requires
            the snapshot pool and persistent slot map.
        intermediate_state_indices (Tensor, optional): [batch] pool row per
            batch row; defaults to the slot map. Values outside the pool
            skip the snapshot for that row.
        impl (str): Implementation selection: "auto", "triton" or
            "torch_native". Default: "auto".
    """
    update = get_impl_by_name("mamba.selective_state_update", impl)
    if out is None:
        raise ValueError("out must be a preallocated tensor")
    state, x, dt, A, B, C, D, z, dt_bias, out = _normalize(
        state, x, dt, A, B, C, D, z, dt_bias, out
    )
    _validate(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        out,
        state_batch_indices,
        intermediate_states_buffer,
        cache_steps,
        intermediate_state_indices,
        retrieve_parent_token if update is _torch_native_impl else None,
    )
    return update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        state_batch_indices=state_batch_indices,
        pad_slot_id=pad_slot_id,
        out=out,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
        intermediate_state_indices=intermediate_state_indices,
    )
