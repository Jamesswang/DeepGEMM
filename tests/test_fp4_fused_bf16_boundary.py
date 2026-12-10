"""Fused FP4 activation must retain the unfused BF16 GEMM-output boundary."""

import pytest


@pytest.fixture(scope="module")
def backend():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("An M890 device and a native DeepGEMM build are required")
    import deep_gemm

    return torch, deep_gemm


@pytest.mark.parametrize("rows", [1, 6, 16, 33, 128])
@pytest.mark.parametrize("explicit_tiles", [False, True])
@pytest.mark.parametrize("off_shard", [False, True])
def test_fused_quantization_matches_bf16_intermediate(
    backend, rows, explicit_tiles, off_shard
):
    torch, dg = backend
    torch.manual_seed(817 + rows)
    hidden, intermediate, experts, topk = 2048, 512, 4, 2
    packed_x = torch.randint(
        0, 256, (rows, hidden // 2), device="cuda", dtype=torch.uint8
    )
    x_scales = torch.randint(
        123, 126, (rows, hidden // 32), device="cuda", dtype=torch.uint8
    )
    _, x_scales = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4, False, weight_scale=x_scales
    )
    x = (packed_x, x_scales)
    packed_weight = torch.randint(
        0, 256, (experts, 2 * intermediate, hidden // 2),
        device="cuda", dtype=torch.uint8,
    )
    weight_scales = torch.randint(
        119, 122, (experts, 2 * intermediate, hidden // 32),
        device="cuda", dtype=torch.uint8,
    )
    ordinary_weight = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4, False, packed_weight, weight_scales
    )
    interleaved_weight = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4, True, packed_weight, weight_scales
    )
    ids = torch.arange(rows * topk, device="cuda", dtype=torch.int32)
    ids = ids.reshape(rows, topk) % experts
    if off_shard:
        ids[:, 1] = -1
    config = (dg.get_num_sms(), 16, 64, 256, 16, 32, 2) if explicit_tiles else None
    ordinary_meta = dg.moe_align_block_size(
        packed_x, ordinary_weight[0], ids, perchannel_quant=False, config=config
    )
    fused_meta = dg.moe_align_block_size(
        packed_x, interleaved_weight[0], ids, perchannel_quant=False, config=config,
        enable_act_and_quant_fusing=True,
    )
    ordinary_config, counts, blocks, tokens, num_blocks, inverse, expert_rows = ordinary_meta
    fused_config, fused_counts, fused_blocks, fused_tokens, fused_num_blocks, fused_inverse, _ = fused_meta
    torch.testing.assert_close(counts, fused_counts, rtol=0, atol=0)
    live = ids.flatten() >= 0
    ordinary_rows = inverse.flatten()[live].long()
    fused_rows = fused_inverse.flatten()[live].long()
    assert (ordinary_rows >= 0).all() and (fused_rows >= 0).all()
    mid = torch.empty(
        rows * topk, 2 * intermediate, device="cuda", dtype=torch.bfloat16
    )
    fused_codes = torch.empty(
        rows * topk, intermediate // 2, device="cuda", dtype=torch.uint8
    )
    fused_scales = torch.empty(
        rows * topk, intermediate // 64, device="cuda", dtype=torch.uint16
    )

    def unfused():
        dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
            x, ordinary_weight, mid, counts, blocks, tokens, num_blocks, ordinary_config
        )
        return dg.activation_and_mul(
            dg.ActivationMode.SILU, dg.QuantMode.MXFP4, mid, route_ids=expert_rows
        )

    def fused():
        dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
            x, interleaved_weight, fused_codes, fused_counts, fused_blocks,
            fused_tokens, fused_num_blocks, fused_config,
            out_scale=fused_scales, activation_type="silu_and_mul",
        )

    def check(codes, scales):
        torch.testing.assert_close(
            codes[ordinary_rows], fused_codes[fused_rows], rtol=0, atol=0
        )
        # Index uint16 scale pairs through their signed storage view.
        torch.testing.assert_close(
            scales.view(torch.int16)[ordinary_rows],
            fused_scales.view(torch.int16)[fused_rows], rtol=0, atol=0,
        )

    reference_codes, reference_scales = unfused()
    fused()
    check(reference_codes, reference_scales)

    # Warm both kernels before capture. Reuse addresses while changing inputs;
    # the reference remains the ordinary BF16-output GEMM plus native activation.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_codes, graph_scales = unfused()
        fused()
    for _ in range(2):
        packed_x.random_(0, 256)
        graph.replay()
        check(graph_codes, graph_scales)
