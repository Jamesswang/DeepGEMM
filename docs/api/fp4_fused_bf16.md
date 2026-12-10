# Optional BF16 boundary in routed FP4 fusion

`m_grouped_gemm_fp4_fp4_bf16_nt_fused` (also exported as
`m_grouped_fp4_gemm_nt_fused`) accepts the keyword-only argument
`preserve_bf16_boundary=False`. The default preserves the original behavior:
activation consumes FP32 GEMM accumulators directly, before MXFP4 quantization.

Pass `preserve_bf16_boundary=True` to retain the intermediate rounding of an
unfused BF16-output GEMM followed by activation and MXFP4 quantization:

1. Accumulate the GEMM in FP32.
2. Round each gate/up accumulator to BF16 and widen it back to FP32.
3. Apply the selected activation, including its existing clamp ordering.
4. Quantize the activated values to MXFP4 with the existing scale calculation.

```python
deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
    lhs, interleaved_rhs, out, m_rows, expert_ids_and_cumsum,
    sorted_token_ids, aligned_num_m_blocks, configs,
    out_scale=out_scale,
    activation_type="silu_and_mul",
    preserve_bf16_boundary=True,
)
```

The boundary stays in registers; no BF16 intermediate is written to device
memory. The API writes `out` and `out_scale` in place and returns `None`.
Routing, weight layouts and quantization formats are unchanged. Activation
fusion still requires the existing interleaved gate/up weight preparation.
Enabling the boundary without `out_scale` raises an error.

## Scope and compilation

The option applies only to this routed fused API, including its supported SiLU
and STEP variants. It is not restricted to single-request decode. Other grouped
APIs and FP4 MegaMoE continue to use the default FP32 activation behavior; the
shared epilogue's new template parameter defaults to false.

The flag is a compile-time kernel specialization. It is included in generated
source, which the existing JIT hashes for both its in-memory and disk caches.
The two modes therefore have distinct cache entries. Disabling the flag removes
the extra conversions at compile time. Warm the selected mode before graph
capture; no global environment variable or separate cache switch is required.

## Deployment

Build and deploy the Python package, native extension and JIT headers together.
Pin the source commit or a released package version that contains this API;
copying just the header or changing a Python capability constant is insufficient.
Until a release includes the option, use a wheel built from the pinned commit.

The experimental `FUSED_MOE_BF16_BOUNDARY_ABI` constant is removed. Integrations
must explicitly pass `preserve_bf16_boundary=True` when they require BF16
rounding, and update their dependency pin. An older native extension rejects
the keyword; callers must not catch that error and silently omit the option.

## Regression coverage

`tests/test_fp4_fused_bf16_boundary.py` compares the enabled mode's packed MXFP4
values and scales exactly with BF16-output GEMM plus standalone activation.
It covers small and larger row counts, automatic and explicit tiles, off-shard
routes, SiLU/STEP clamp ordering, changed inputs and graph replay. A constructed
rounding-sensitive input checks the default and both explicit modes against
known output bytes, alternating the modes in both compilation orders and in a
single graph. Invalid use without activation fusion must fail.

Run on an M890 device with this source build installed:

```bash
python -m pytest -q tests/test_fp4_fused_bf16_boundary.py
python tests/test_fp4_core.py --func GroupedFusedSiluAndMulPostQuant
python tests/test_fp4_core.py --func GroupedMaskedSiluAndMulPostQuant
python tests/test_fp4_core.py --func GroupedNoPadSiluAndMulPostQuant
```

The existing fused references retain FP32 activation semantics. Matching the
unfused BF16 boundary does not establish end-to-end model accuracy or a
performance improvement; benchmark and evaluate the intended execution path.
