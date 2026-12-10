"""Opt-in BF16 rounding and the default FP32 fused activation contract."""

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
@pytest.mark.parametrize(
    "activation_type,limit",
    [("silu_and_mul", 0.0), ("silu_and_mul", 10.0), ("silu_and_mul_step", 10.0)],
)
def test_fused_quantization_matches_bf16_intermediate(
    backend, rows, explicit_tiles, off_shard, activation_type, limit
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
    # The routed API consumes plain K-major activation scale pairs. Only
    # weight scales use preprocess_weights_and_scales' reordered layout.
    x = (packed_x, x_scales.view(torch.uint16))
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
            (dg.ActivationMode.SILU_STEP if activation_type == "silu_and_mul_step"
             else dg.ActivationMode.SILU),
            dg.QuantMode.MXFP4, mid, route_ids=expert_rows, swiglu_limit=limit,
        )

    def fused():
        dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
            x, interleaved_weight, fused_codes, fused_counts, fused_blocks,
            fused_tokens, fused_num_blocks, fused_config,
            out_scale=fused_scales, activation_type=activation_type,
            swiglu_limit=limit, preserve_bf16_boundary=True,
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


def _rounding_sensitive_case(torch, dg, intermediate):
    """Exact FP4 inputs yield gate=64 and up[0]=1.75-2**-10.

    BF16 rounds up[0] to 1.75. The other up columns equal 6, so the
    activation's MXFP4 scale is 64. The first output rounds to 1.5 in
    FP32 mode and to 2 in BF16 mode (the even endpoint of the FP4 tie).
    """
    hidden, experts = 512, 2
    packed_x = torch.zeros((1, hidden // 2), device="cuda", dtype=torch.uint8)
    packed_x[0, 0] = 0x12  # x[0:2] = [1, 0.5]
    packed_x[0, 16] = 0x02  # x[32] = 2**-10 after scaling
    x_scales = torch.full((1, hidden // 32), 127, device="cuda", dtype=torch.uint8)
    x_scales[0, 1] = 117
    x_scales = x_scales.view(torch.uint16)
    weight = torch.zeros(
        (experts, 2 * intermediate, hidden // 2), device="cuda", dtype=torch.uint8
    )
    weight[:, :intermediate, 0] = 0x02
    weight[:, intermediate:, 0] = 0x07  # remaining up columns = 6
    weight[:, intermediate, 0] = 0x13  # 1.5 * 1 + 0.5 * 0.5
    weight[:, intermediate, 16] = 0x0A  # subtract x[32]
    scales = torch.full(
        (experts, 2 * intermediate, hidden // 32), 127,
        device="cuda", dtype=torch.uint8,
    )
    scales[:, :intermediate, 0] = 133  # gate = 1 * 64
    fused_weight = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4, True, weight, scales
    )
    ids = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    config, counts, blocks, tokens, num_blocks, _, _ = dg.moe_align_block_size(
        packed_x, fused_weight[0], ids, perchannel_quant=False,
        enable_act_and_quant_fusing=True,
    )
    codes = torch.empty((1, intermediate // 2), device="cuda", dtype=torch.uint8)
    out_scales = torch.empty((1, intermediate // 64), device="cuda", dtype=torch.uint16)
    return (
        ((packed_x, x_scales), fused_weight, codes, counts, blocks, tokens, num_blocks, config),
        out_scales,
    )


@pytest.mark.parametrize("first_mode", [False, True])
def test_default_and_explicit_modes_have_independent_cached_kernels(backend, first_mode):
    torch, dg = backend
    # Distinct N values let each parametrization populate its own specialization
    # in the requested order, regardless of other tests in the same process.
    intermediate = 128 if first_mode else 256
    args, scales = _rounding_sensitive_case(torch, dg, intermediate)

    def run(mode):
        kwargs = {} if mode is None else {"preserve_bf16_boundary": mode}
        dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
            *args, out_scale=scales, activation_type="silu_and_mul", **kwargs
        )
        return args[2].clone(), scales.view(torch.int16).clone()

    def check(result, mode):
        codes, scale_pairs = result
        expected = torch.full_like(codes, 0x77)
        expected[0, 0] = 0x74 if mode else 0x73
        torch.testing.assert_close(codes, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            scale_pairs, torch.full_like(scale_pairs, 0x8585 - 0x10000), rtol=0, atol=0
        )

    modes = (first_mode, not first_mode, None, first_mode, not first_mode)
    for mode in modes:
        check(run(mode), mode)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = [run(mode) for mode in modes]
    for _ in range(2):
        graph.replay()
        for result, mode in zip(results, modes):
            check(result, mode)


def test_bf16_boundary_requires_activation_fusion(backend):
    torch, dg = backend
    args, _ = _rounding_sensitive_case(torch, dg, 64)
    with pytest.raises(RuntimeError, match="preserve_bf16_boundary requires"):
        dg.m_grouped_gemm_fp4_fp4_bf16_nt_fused(*args, preserve_bf16_boundary=True)
