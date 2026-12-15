## Formal fitness metric

This report uses the **Interactive Fitness Index (IFI-10)**, a dimensionless 0–100 score based on median warm-generation latency:

\[
\boxed{\mathrm{IFI}_{10} = \frac{100}{1 + T_{50}/10}}
\]

where:

- \(T_{50}\) is the median of the five generation times, in seconds.
- 10 seconds is the chosen reference latency for an interactive image-generation workflow.
- Higher values indicate lower latency.
- A 10-second median maps to 50 points; a 2-second median maps to 83.33 points; a 100-second median maps to 9.09 points.

## Five trials per machine and step count

Each row is one machine and one inference-step setting. The five run columns are the five repetitions.

| Machine | Steps | Run 1 (s) | Run 2 (s) | Run 3 (s) | Run 4 (s) | Run 5 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Ryzen 7 9700X + RX 7600 | 1 | 1.42 | 1.67 | 1.45 | 1.34 | 1.43 |
| Ryzen 7 9700X + RX 7600 | 2 | 2.03 | 1.76 | 2.15 | 2.03 | 2.20 |
| Ryzen 7 9700X + RX 7600 | 3 | 2.17 | 2.52 | 2.18 | 2.88 | 2.37 |
| Ryzen 7 9700X + RX 7600 | 4 | 3.05 | 3.21 | 2.97 | 3.60 | 3.50 |
| Celeron N4020 + UHD 600 | 1 | 188.99 | 215.51 | 215.76 | 196.48 | 215.18 |
| Celeron N4020 + UHD 600 | 2 | 410.66 | 426.40 | 369.47 | 338.97 | 406.40 |
| Celeron N4020 + UHD 600 | 3 | 550.41 | 547.64 | 620.21 | 560.82 | 546.17 |
| Celeron N4020 + UHD 600 | 4 | 725.75 | 732.53 | 800.18 | 830.09 | 782.49 |

## Descriptive statistics and fitness scores

Standard deviation is the **sample** standard deviation across the five  repetitions. Min and max are the observed extrema among those five draws. These are not confidence intervals.

| Machine | Steps | Mean (s) | Median (s) | Sample SD (s) | Min (s) | Max (s) | IFI-10 | Est. img/min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ryzen 7 9700X + RX 7600 | 1 | 1.46 | 1.43 | 0.12 | 1.34 | 1.67 | 87.49 | 40.99 |
| Ryzen 7 9700X + RX 7600 | 2 | 2.03 | 2.03 | 0.17 | 1.76 | 2.20 | 83.09 | 29.51 |
| Ryzen 7 9700X + RX 7600 | 3 | 2.43 | 2.37 | 0.29 | 2.17 | 2.88 | 80.81 | 24.73 |
| Ryzen 7 9700X + RX 7600 | 4 | 3.27 | 3.21 | 0.28 | 2.97 | 3.60 | 75.68 | 18.36 |
| Celeron N4020 + UHD 600 | 1 | 206.39 | 215.18 | 12.74 | 188.99 | 215.76 | 4.44 | 0.29 |
| Celeron N4020 + UHD 600 | 2 | 390.38 | 406.40 | 35.51 | 338.97 | 426.40 | 2.40 | 0.15 |
| Celeron N4020 + UHD 600 | 3 | 565.05 | 550.41 | 31.36 | 546.17 | 620.21 | 1.78 | 0.11 |
| Celeron N4020 + UHD 600 | 4 | 774.21 | 782.49 | 44.59 | 725.75 | 830.09 | 1.26 | 0.08 |

Throughput is calculated as \(60 / \text{mean seconds per image}\), assuming sequential single-image generation and no queueing or batch effects.