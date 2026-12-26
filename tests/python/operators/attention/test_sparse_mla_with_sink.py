"""Model-shaped sparse MLA and sink regressions with synthetic inputs."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

_STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.012, rtol=0.02)}


def generate_data(tokens, heads, paged, width=2176, *, multi=False):
    """Gather a strided history and the contiguous tail from reversed pages."""
    with torch.device("cpu"):
        gen = torch.Generator().manual_seed(42)
        size = 4096 if width == 2176 else 128
        pages = size // 64
        batch = 2 if multi else 1
        q = torch.randn(tokens, heads, 576, generator=gen).bfloat16()
        k = torch.randn(batch * pages, 64, 1, 576, generator=gen).bfloat16()
        table = (
            torch.arange(batch * pages, dtype=torch.int32).flip(0).reshape(batch, pages)
        )
        cache = k if paged else k.flip(0).flatten(0, 1)
        sink = torch.linspace(-90, 90, heads)
        sink[1:3] = torch.tensor([4.0, 5.0])
        ids = torch.zeros(tokens, width, dtype=torch.int32)
        prefix, window = (2048, 128) if width == 2176 else (32, 16)
        lengths = torch.full((tokens,), prefix + window, dtype=torch.int32)
        for r in range(tokens):
            end = size - tokens + r + 1
            ids[r, :prefix] = torch.arange(prefix) * (end - window) // prefix
            ids[r, prefix : prefix + window] = torch.arange(end - window, end)
        if width != 2176:
            # Trailing zeros are deliberately live-looking padding.
            lengths[0] = 0
        if multi:
            ids[:, 0] = torch.tensor([7, 7, 23])
            lengths.fill_(1)
        kv_lens = torch.full((batch,), size, dtype=torch.int32)
        data = dict(
            query=q[..., :512].contiguous(),
            key=cache[..., :512].contiguous(),
            query_rope=q[..., 512:].contiguous(),
            key_rope=cache[..., 512:].contiguous(),
            indices=ids,
            lengths=lengths,
            sink=sink,
            scale_value=576**-0.5,
            actual_seq_lengths_query=torch.tensor(
                [1, tokens] if multi else [tokens], dtype=torch.int32
            ),
            actual_seq_lengths_kv=(
                kv_lens if paged else kv_lens.cumsum(0, dtype=torch.int32)
            ),
            block_table=table if paged else None,
        )
        return {
            k: v.npu() if isinstance(v, torch.Tensor) else v for k, v in data.items()
        }


@pytest.mark.parametrize(
    "tokens,heads,paged,width,multi,monitor",
    [
        pytest.param(1, 8, True, 2176, False, True, id="decode-2048-plus-128"),
        pytest.param(128, 8, False, 2176, False, True, id="prefill-2048-plus-128"),
        pytest.param(3, 32, True, 128, False, False, id="empty-row-and-padded-tail"),
        pytest.param(3, 8, True, 640, True, False, id="two-requests-reversed-pages"),
        pytest.param(3, 8, False, 640, True, False, id="two-requests-cumulative-kv"),
        pytest.param(
            5,
            8,
            False,
            128,
            False,
            False,
            id="partial-triton-tile",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_sparse_mla_with_sink(tokens, heads, paged, width, multi, monitor):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(tokens, heads, paged, width, multi=multi)
    executor = check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)
    check_performance(executor, enable_perf=monitor)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case", ["heads", "page", "missing", "batch", "table", "empty-kv", "dtype", "scale"]
)
def test_invalid_metadata(case):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(3, 8, True, 128)
    if case == "heads":
        data["query"] = data["query"][:, :1].expand(-1, 65, -1)
    elif case == "page":
        data["key"] = data["key"][:, :17]
    elif case == "missing":
        data["actual_seq_lengths_query"] = None
    elif case == "batch":
        data["actual_seq_lengths_kv"] = data["actual_seq_lengths_kv"].repeat(2)
    elif case == "table":
        data["block_table"] = data["block_table"].flatten()
    elif case == "empty-kv":
        for name in ("key", "key_rope"):
            data[name] = data[name][:0]
    elif case == "dtype":
        data["lengths"] = data["lengths"].long()
    else:
        data["scale_value"] = float("nan")
    with pytest.raises(ValueError):
        sparse_mla_with_sink(**data, impl="torch_native")


@pytest.mark.extra_checks
@pytest.mark.parametrize("count", [1, 2], ids=["one-key", "two-equal-keys"])
def test_large_equal_logits(count):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(1, 8, False, 128)
    for name in ("query", "key", "query_rope", "key_rope"):
        data[name].zero_()
    data["query"][..., 0] = 8192
    data["key"][..., 0] = 16384
    data["scale_value"] = 1.0
    data["sink"].fill_(2**27)
    data["lengths"].fill_(count)
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("tokens,multi", [(3, True), (9, False)])
def test_padding_does_not_read_nan_value(tokens, multi):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(tokens, 8, False, 640, multi=multi)
    data["indices"][:, 0] = 7
    data["lengths"].fill_(1)
    data["key"][0].fill_(float("nan"))
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("step", [1, 2], ids=["padded-row-stride", "strided-columns"])
def test_strided_indices_across_tiles(step):
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    # Keep trailing positions valid-looking to detect a missing mask on any tile.
    data = generate_data(9, 8, True)
    ids = data["indices"]
    padded = ids.new_empty((9, ids.shape[1] * step + 16))
    view = padded[:, :-16:step]
    view.copy_(ids)
    data["indices"] = view
    data["lengths"] = ids.new_tensor([0, 1, 511, 512, 513, 2047, 2048, 2049, 2176])
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)
    torch.testing.assert_close(view, ids)


@pytest.mark.extra_checks
def test_cancelling_values():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    data = generate_data(1, 8, False, 128)
    for name in ("query", "key", "query_rope", "key_rope"):
        data[name].zero_()
    data["query"][..., 0] = 24
    data["key"][0, 0, 0] = 1
    data["key"][0, 0, 1] = 8
    data["key"][1, 0, 1] = -21.75
    data["sink"].fill_(-90)
    data["lengths"].fill_(2)
    data["indices"][0, 1] = 1
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)


@pytest.mark.extra_checks
def test_batched_decode_across_chunks():
    from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

    batch = 128
    data = generate_data(batch, 8, True)
    table = data["block_table"]
    # Share the cache but give each request a different logical page order.
    rows = torch.arange(batch, device=table.device, dtype=torch.int32)
    data["block_table"] = (table + rows[:, None]) % table.shape[1]
    data["actual_seq_lengths_query"] = rows + 1
    data["actual_seq_lengths_kv"] = data["actual_seq_lengths_kv"].repeat(batch)
    check_accuracy(sparse_mla_with_sink, kwargs=data, standard=_STANDARD)
