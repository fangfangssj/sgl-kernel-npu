"""Independent FP32 reference with an explicit zero-value sink logit."""

import torch


def sparse_mla_with_sink(args, sink, lengths):
    query = args["query"]
    key = args["key"]
    table = args["block_table"]
    q_ends = args["actual_seq_lengths_query"]
    kv_ends = args["actual_seq_lengths_kv"]
    ids = args["sparse_indices"]
    t, width = ids.shape
    rows = torch.arange(t, dtype=torch.int32, device=query.device)
    requests = (rows[:, None] >= q_ends).sum(1).clamp_max(q_ends.numel() - 1)
    cols = torch.arange(width, dtype=torch.int32, device=query.device)
    valid = (cols < lengths[:, None]) & (ids >= 0)
    ids = ids.masked_fill(~valid, 0).long()
    if table is None:
        starts = torch.cat((kv_ends.new_zeros(1), kv_ends[:-1]))
        slots = ids + starts[requests, None]
    else:
        page = key.shape[1]
        slots = table[requests[:, None], ids // page].long() * page + ids % page
    # Masked entries may point to an unallocated page of an empty request.
    slots = slots.masked_fill(~valid, 0)
    q = torch.cat((query, args["query_rope"]), -1).float()
    k = key.reshape(-1, 512)
    rope = args["key_rope"].reshape(-1, 64)
    result = []
    # Bound the gathered KV scratch to 32K positions per chunk (one row minimum).
    chunk = max(1, 32768 // width)
    for start in range(0, t, chunk):
        r = slice(start, start + chunk)
        v = k[slots[r]].float()
        # A padded slot may alias uninitialized storage, and zero times NaN is NaN.
        v.masked_fill_(~valid[r, :, None], 0.0)
        keys = torch.cat((v, rope[slots[r]].float()), -1)
        scores = torch.bmm(q[r], keys.transpose(1, 2)) * args["scale_value"]
        scores = scores.masked_fill(~valid[r, None, :], -torch.inf)
        logits = torch.cat(
            (scores, sink[None, :, None].expand(scores.shape[0], -1, -1)), -1
        )
        weights = logits.softmax(-1)[..., :-1]
        result.append(torch.bmm(weights, v).to(query.dtype))
    return torch.cat(result)
