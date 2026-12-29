# Stage 3: Mechanistic Layer-Wise Correctness vs. Cross-Item Drift Probing

| Model | Suite | Best Layer (Rank) | Peak Diff-Rank CV% | Peak Global-Indep CV% | Final Layer Diff-Rank% | Final Layer Global-Indep% | Final Layer ICC(mu) | Final Cos(Unembed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Base | `original_step` | L22/36 | 96.0% | 89.0% (L27) | 93.0% | 86.0% | 0.906 | +0.101 |
| Qwen3-8B-Base | `multistep_sixdomain` | L36/36 | 83.3% | 40.8% (L36) | 83.3% | 40.8% | 0.987 | +0.045 |
| Qwen3-4B-Base | `original_step` | L20/36 | 94.0% | 87.0% (L22) | 84.0% | 84.0% | 0.494 | +0.115 |
| Qwen3-4B-Base | `multistep_sixdomain` | L36/36 | 79.2% | 35.8% (L36) | 79.2% | 35.8% | 0.979 | +0.027 |
| Qwen3-8B-Instruct | `original_step` | L17/36 | 95.0% | 91.0% (L25) | 90.0% | 85.0% | 0.933 | +0.126 |
| Qwen3-8B-Instruct | `multistep_sixdomain` | L20/36 | 76.7% | 30.8% (L22) | 72.5% | 30.8% | 0.868 | +0.103 |
| Qwen3-14B-Instruct | `original_step` | L23/40 | 95.0% | 91.0% (L40) | 93.0% | 91.0% | 0.712 | +0.103 |
| Qwen3-14B-Instruct | `multistep_sixdomain` | L39/40 | 81.7% | 55.8% (L40) | 79.2% | 55.8% | 0.819 | +0.110 |
| Qwen2.5-Math-7B-Instruct | `original_step` | L17/28 | 94.0% | 84.0% (L19) | 92.0% | 79.0% | 0.666 | +0.172 |
| Qwen2.5-Math-7B-Instruct | `multistep_sixdomain` | L19/28 | 73.3% | 28.3% (L11) | 70.0% | 27.5% | 0.915 | +0.128 |
| DeepSeek-R1-Distill-Qwen-7B | `original_step` | L24/28 | 94.0% | 84.0% (L28) | 93.0% | 84.0% | 0.938 | +0.101 |
| DeepSeek-R1-Distill-Qwen-7B | `multistep_sixdomain` | L28/28 | 76.7% | 30.8% (L13) | 76.7% | 30.8% | 0.978 | +0.006 |
| DeepSeek-R1-Distill-Llama-8B | `original_step` | L3/32 | 88.0% | 80.0% (L28) | 88.0% | 68.0% | 0.899 | +0.043 |
| DeepSeek-R1-Distill-Llama-8B | `multistep_sixdomain` | L9/32 | 67.5% | 20.8% (L27) | 60.0% | 9.2% | 0.913 | +0.040 |
| DeepSeek-R1-Distill-Qwen-14B | `original_step` | L24/48 | 93.0% | 88.0% (L31) | 88.0% | 87.0% | 0.782 | +0.104 |
| DeepSeek-R1-Distill-Qwen-14B | `multistep_sixdomain` | L48/48 | 78.3% | 42.5% (L48) | 78.3% | 42.5% | 0.918 | +0.092 |
| Mistral-7B-Instruct-v0.3 | `original_step` | L13/32 | 84.0% | 73.0% (L32) | 76.0% | 73.0% | 0.977 | +0.136 |
| Mistral-7B-Instruct-v0.3 | `multistep_sixdomain` | L7/32 | 75.0% | 20.0% (L32) | 65.0% | 20.0% | 0.986 | +0.062 |
| Qwen3-1.7B-Base | `original_step` | L16/28 | 92.0% | 75.0% (L18) | 88.0% | 75.0% | 0.882 | +0.136 |
| Qwen3-1.7B-Base | `multistep_sixdomain` | L18/28 | 75.8% | 27.5% (L16) | 75.8% | 27.5% | 0.977 | +0.083 |
