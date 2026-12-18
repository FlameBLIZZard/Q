| Model | Quant | Size (GB) | MMLU | GSM8K | Quiz avg | Decode tok/s | Load (s) |
|---|---|---|---|---|---|---|---|
| gemma2:9b-instruct | q3_K_M | 4.76 | 73.4% | 88.0% | 80.7% | 110 | 3.0 |
| gemma2:9b-instruct | q4_K_M | 5.76 | 72.6% | 89.6% | 81.1% | 99 | 11.2 |
| gemma2:9b-instruct | q6_K | 7.59 | 73.0% | 89.2% | 81.1% | 85 | 5.6 |
| gemma2:9b-instruct | q8_0 | 9.83 | 73.6% | 91.2% | 82.4% | 68 | 6.9 |
| llama3.1:8b-instruct | q3_K_M | 4.02 | 63.6% | 83.6% | 73.6% | 150 | 26.4 |
| llama3.1:8b-instruct | q4_K_M | 4.92 | 64.8% | 84.8% | 74.8% | 131 | 30.0 |
| llama3.1:8b-instruct | q6_K | 6.60 | 66.2% | 88.8% | 77.5% | 110 | 39.6 |
| llama3.1:8b-instruct | q8_0 | 8.54 | 65.8% | 88.4% | 77.1% | 91 | 50.7 |
| llama3.2:3b-instruct | q3_K_M | 1.69 | 53.0% | 76.4% | 64.7% | 260 | 11.3 |
| llama3.2:3b-instruct | q4_K_M | 2.02 | 56.4% | 81.6% | 69.0% | 236 | 13.4 |
| llama3.2:3b-instruct | q6_K | 2.64 | 56.2% | 82.0% | 69.1% | 211 | 17.0 |
| llama3.2:3b-instruct | q8_0 | 3.42 | 55.4% | 81.2% | 68.3% | 168 | 20.9 |
| phi3.5:3.8b-mini-instruct | q3_K_M | 1.96 | 65.0% | 85.2% | 75.1% | 230 | 13.1 |
| phi3.5:3.8b-mini-instruct | q4_K_M | 2.39 | 69.0% | 88.4% | 78.7% | 208 | 15.3 |
| phi3.5:3.8b-mini-instruct | q6_K | 3.14 | 69.8% | 88.0% | 78.9% | 183 | 19.2 |
| phi3.5:3.8b-mini-instruct | q8_0 | 4.06 | 69.6% | 88.8% | 79.2% | 143 | 25.6 |
| qwen2.5:3b-instruct | q3_K_M | 1.59 | 51.0% | 57.2% | 54.1% | 245 | 2.2 |
| qwen2.5:3b-instruct | q4_K_M | 1.93 | 63.2% | 87.6% | 75.4% | 220 | 12.8 |
| qwen2.5:3b-instruct | q6_K | 2.54 | 68.6% | 87.6% | 78.1% | 193 | 15.9 |
| qwen2.5:3b-instruct | q8_0 | 3.29 | 67.4% | 86.4% | 76.9% | 163 | 20.0 |
| qwen2.5:7b-instruct | q3_K_M | 3.81 | 71.2% | 90.4% | 80.8% | 154 | 25.5 |
| qwen2.5:7b-instruct | q4_K_M | 4.68 | 72.6% | 91.6% | 82.1% | 137 | 28.4 |
| qwen2.5:7b-instruct | q6_K | 6.25 | 71.8% | 90.8% | 81.3% | 118 | 3.9 |
| qwen2.5:7b-instruct | q8_0 | 8.10 | 71.6% | 90.8% | 81.2% | 95 | 52.4 |

gemma2:9b-instruct: Q4_K_M keeps 98.4% of Q8_0 quiz accuracy at 1.46x decode speed
llama3.1:8b-instruct: Q4_K_M keeps 97.0% of Q8_0 quiz accuracy at 1.44x decode speed
llama3.2:3b-instruct: Q4_K_M keeps 101.0% of Q8_0 quiz accuracy at 1.40x decode speed
phi3.5:3.8b-mini-instruct: Q4_K_M keeps 99.4% of Q8_0 quiz accuracy at 1.45x decode speed
qwen2.5:3b-instruct: Q4_K_M keeps 98.0% of Q8_0 quiz accuracy at 1.35x decode speed
qwen2.5:7b-instruct: Q4_K_M keeps 101.1% of Q8_0 quiz accuracy at 1.44x decode speed
mean over 6 models: 99.2% at 1.42x
