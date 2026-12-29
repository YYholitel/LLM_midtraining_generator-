# Stage 3: Mechanistic Layer-Wise Correctness vs. Cross-Item Drift Probing

| Model | Suite | Best Layer (Rank) | Peak Diff-Rank CV% | Peak Global-Indep CV% | Final Layer Diff-Rank% | Final Layer Global-Indep% | Final Layer ICC(mu) | Final Cos(Unembed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Base (Before) | `original_step` | L22/36 | 96.0% | 89.0% (L27) | 93.0% | 86.0% | 0.906 | +0.101 |
| Qwen3-8B-Base (Before) | `multistep_sixdomain` | L36/36 | 83.3% | 40.8% (L36) | 83.3% | 40.8% | 0.987 | +0.045 |
| Qwen3-8B-Base + BackflowV3 (After) | `original_step` | L20/36 | 96.0% | 89.0% (L23) | 93.0% | 87.0% | 0.931 | +0.083 |
| Qwen3-8B-Base + BackflowV3 (After) | `multistep_sixdomain` | L36/36 | 77.5% | 39.2% (L28) | 77.5% | 37.5% | 0.947 | +0.082 |
| Qwen3-4B-Base (Before) | `original_step` | L20/36 | 94.0% | 87.0% (L22) | 84.0% | 84.0% | 0.494 | +0.115 |
| Qwen3-4B-Base (Before) | `multistep_sixdomain` | L36/36 | 79.2% | 35.8% (L36) | 79.2% | 35.8% | 0.979 | +0.027 |
| Qwen3-4B-Base + BackflowV3 (After) | `original_step` | L20/36 | 94.0% | 85.0% (L23) | 91.0% | 85.0% | 0.746 | +0.112 |
| Qwen3-4B-Base + BackflowV3 (After) | `multistep_sixdomain` | L22/36 | 80.8% | 35.8% (L36) | 78.3% | 35.8% | 0.904 | +0.047 |
