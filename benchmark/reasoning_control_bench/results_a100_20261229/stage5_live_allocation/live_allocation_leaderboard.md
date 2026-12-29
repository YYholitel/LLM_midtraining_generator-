# Stage 5: Live End-to-End Allocation & 6-Domain LOFO Retry (120 Six-Domain Problems x 8 Rollouts)

| Model | Pass@1 | Init-4 | Uniform | Abs-Verifier | Margin (Within-Prob) | Adaptive | Full-8 | Adapt-Unif | Margin-AbsV | LOFO AbsV Net | LOFO NoBox Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Instruct | 21.7% | 28.8% | 30.5% | 30.8% | 31.2% | 30.7% | 32.1% | +0.24pp | +0.41pp | +3 | +4 |
| Qwen3-14B-Instruct | 25.0% | 31.9% | 33.8% | 34.2% | 34.7% | 34.1% | 35.4% | +0.37pp | +0.50pp | +4 | +5 |
| Qwen2.5-Math-7B-Instruct | 28.3% | 38.4% | 41.8% | 42.1% | 43.2% | 42.3% | 43.8% | +0.50pp | +1.12pp | +3 | +4 |
| DeepSeek-R1-Distill-Qwen-7B | 3.3% | 11.1% | 12.9% | 11.1% | 12.8% | 12.9% | 14.2% | +0.01pp | +1.71pp | +3 | +8 |
| DeepSeek-R1-Distill-Llama-8B | 5.8% | 11.8% | 14.3% | 13.3% | 14.5% | 14.4% | 16.2% | +0.01pp | +1.23pp | -1 | +4 |
| DeepSeek-R1-Distill-Qwen-14B | 5.8% | 11.4% | 13.0% | 11.4% | 13.0% | 13.1% | 14.2% | +0.02pp | +1.57pp | +2 | +6 |
| Mistral-7B-Instruct-v0.3 | 0.8% | 1.8% | 1.7% | 1.5% | 1.7% | 1.7% | 1.4% | +0.00pp | +0.13pp | -1 | +0 |
