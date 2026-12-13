# Turing tilewise NVFP4 prompt screen

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

A short CUDA probe tested whether decoding each packed NVFP4 weight tile
inside an FP16 tensor-core product could beat converting the whole
matrix before cuBLAS. The straightforward WMMA layout was too slow to
replace the current path. It was not added to Sandstone.

The probe used the 17,408 x 5,120 FFN geometry and 512 prompt rows on
one RTX 8000 at its 250 W limit. Packed weights and FP16 activations
were synthetic, with the production NVFP4 block layout. The baseline
converted every weight to FP16 and called the current FP32-output
`cublasGemmEx` algorithm. The fused kernel decoded weights into shared
memory for each 16-column K step, then used FP16 WMMA with FP32
accumulators. Timing excludes activation preparation and output scaling
in both paths.

| Product, microseconds per call | First run | Second run |
| --- | ---: | ---: |
| Convert full weights, then cuBLAS | 1,958.187 | 1,953.392 |
| Fused, 64-token tile | 11,773.946 | 10,072.357 |
| Fused, 128-token tile | 8,066.912 | 8,311.579 |
| Fused, 256-token tile | Not run | 7,331.163 |

The 64- and 128-token variants matched all 8,912,896 baseline FP32
outputs bit for bit in one check each. The 256-token variant was timed
without an output comparison. No CPU-reference or request-level quality
claim follows from this rejection screen. The first 64-token timing
moved by 1.70 ms between runs; even the fastest fused result was 3.75
times the paired baseline. The earlier 494-row baseline was faster than
this 512-row baseline, but the row counts and sessions differ.

Larger token tiles reduce repeated weight decoding, yet 256 rows still
leave a wide gap. This result rules out this particular unpipelined
layout. The source, build records and raw outputs are in a private
archive with SHA-256
`a7c66683477bb8ced9e9eaeadf9dbd5b7e53237ec0d91cf94b9ed05ec0cad2df`.
The temporary containers and binaries were removed. The installed API
returned HTTP 200.

The [sidecar timing bound](turing-vision-sidecar-residual.md) locates
the remaining non-engine cost for two saved documents. Next action,
owner agent: weigh the retained-weight cache's measured prompt gain
against its shared-host VRAM cost before another kernel change.
