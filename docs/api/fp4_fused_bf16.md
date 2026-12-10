# BF16 boundary in fused FP4 expert epilogues

The fused FP4 activation/quantization epilogue preserves the intermediate
rounding of an unfused BF16-output GEMM followed by activation and MXFP4
quantization:

1. Accumulate the GEMM in FP32.
2. Round each gate/up accumulator to BF16 and widen it back to FP32.
3. Apply the selected activation, including its existing clamp ordering.
4. Quantize the activated values to MXFP4 with the existing scale calculation.

The boundary stays in registers. It does not materialize the unfused BF16
intermediate in device memory. Routing, weight layouts and quantization formats
are unchanged. Activation fusion still requires the existing interleaved
gate/up weight preparation.

## Scope and compatibility

This is a numerical change from applying activation directly to FP32 GEMM
accumulators. `EpilogueSiluAndMulPostQuant` is shared by grouped/routed FP4
GEMMs and the FP4 MegaMoE implementation; all callers of this epilogue inherit
the boundary, including supported SiLU, STEP and SiTU activations. It is not
restricted to single-request decode. Non-activation-fused GEMMs do not use
this epilogue and retain their existing behavior.

`deep_gemm.FUSED_MOE_BF16_BOUNDARY_ABI == 1` advertises this numerical contract
to integrations that explicitly select the fused backend. It is a capability
marker, not an enable/disable switch or a guarantee of a performance gain.
Deploy matching Python code, native extension and JIT headers; setting the
marker on an otherwise unmodified installation does not provide the contract.

## Regression coverage

`tests/test_fp4_fused_bf16_boundary.py` compares the public fused grouped API
against BF16-output GEMM plus standalone activation/quantization. It checks
packed MXFP4 values and scales exactly after restoring logical route order,
with small and larger row counts, automatic and explicit tile selection,
off-shard routes, and graph replay. Existing FP4 fused reference tests also
round the pre-activation GEMM result to BF16 before evaluating activation.

Run on an M890 device with this source build installed:

```bash
python -m pytest -q tests/test_fp4_fused_bf16_boundary.py
python tests/test_fp4_core.py --func GroupedFusedSiluAndMulPostQuant
python tests/test_fp4_core.py --func GroupedMaskedSiluAndMulPostQuant
python tests/test_fp4_core.py --func GroupedNoPadSiluAndMulPostQuant
```

This correctness contract does not establish end-to-end model accuracy or
throughput for every batch size. Benchmark the intended execution path when
changing from either the unfused backend or the previous fused epilogue.
