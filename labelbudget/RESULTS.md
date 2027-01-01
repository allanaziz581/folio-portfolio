# Measured results

Apple M5 Max, Darwin 25.6.0, Python 3.12.14, torch 2.16.0, CPU only. Made by `uv run python -m labelbudget.run configs/full.toml` (227 s with 5 processes) and `uv run python bench/report.py`.

5 seeds. Each seed has its own split, label order and initial weights, and 360 test images. Entries are mean ± standard deviation over seeds, in percent.

## Test accuracy

| Labels | 11 (1%) | 22 (2%) | 54 (5%) | 108 (10%) | 270 (25%) | 1,078 (100%) |
| --- | --- | --- | --- | --- | --- | --- |
| Linear on pixels | 63.8 ± 5.6 | 75.0 ± 4.6 | 84.5 ± 3.0 | 88.9 ± 2.1 | 94.3 ± 0.8 | 96.2 ± 0.8 |
| Linear on untrained transformer | 18.1 ± 2.7 | 31.5 ± 6.2 | 51.1 ± 6.3 | 63.8 ± 6.4 | 78.6 ± 3.3 | 84.9 ± 2.7 |
| CNN | 60.7 ± 5.0 | 77.3 ± 7.2 | 90.4 ± 2.5 | 93.9 ± 1.5 | 97.2 ± 1.1 | 98.9 ± 0.3 |
| Transformer from scratch | 24.2 ± 1.7 | 39.5 ± 8.0 | 60.6 ± 4.3 | 72.2 ± 3.8 | 87.6 ± 1.1 | 94.9 ± 0.7 |
| Transformer, pretrained and fine-tuned | 52.4 ± 4.1 | 66.4 ± 3.2 | 75.4 ± 4.4 | 82.9 ± 1.0 | 91.5 ± 1.1 | 96.3 ± 1.0 |
| Linear on pretrained transformer | 66.7 ± 5.9 | 77.1 ± 5.7 | 83.0 ± 3.8 | 86.6 ± 3.0 | 90.9 ± 1.4 | 94.1 ± 1.0 |

## Test macro-F1

| Labels | 11 (1%) | 22 (2%) | 54 (5%) | 108 (10%) | 270 (25%) | 1,078 (100%) |
| --- | --- | --- | --- | --- | --- | --- |
| Linear on pixels | 62.9 ± 5.8 | 74.5 ± 4.8 | 84.5 ± 3.1 | 89.0 ± 2.1 | 94.3 ± 0.8 | 96.2 ± 0.8 |
| Linear on untrained transformer | 17.9 ± 2.1 | 31.5 ± 6.4 | 51.2 ± 6.2 | 64.0 ± 6.4 | 78.6 ± 3.4 | 85.0 ± 2.7 |
| CNN | 60.9 ± 4.6 | 77.5 ± 6.9 | 90.4 ± 2.5 | 93.9 ± 1.5 | 97.2 ± 1.1 | 98.9 ± 0.3 |
| Transformer from scratch | 22.8 ± 2.7 | 38.3 ± 7.7 | 59.9 ± 4.8 | 72.0 ± 4.0 | 87.6 ± 1.1 | 95.0 ± 0.7 |
| Transformer, pretrained and fine-tuned | 50.6 ± 4.4 | 65.3 ± 3.5 | 75.1 ± 4.2 | 82.9 ± 1.0 | 91.5 ± 1.1 | 96.3 ± 1.0 |
| Linear on pretrained transformer | 66.1 ± 6.2 | 77.2 ± 5.7 | 83.0 ± 3.8 | 86.6 ± 3.0 | 90.9 ± 1.4 | 94.1 ± 1.0 |

Highest mean accuracy at each budget: 11 labels, Linear on pretrained transformer; 22 labels, CNN; 54 labels, CNN; 108 labels, CNN; 270 labels, CNN; 1,078 labels, CNN.

## Labels needed

Smallest budget tried whose mean test accuracy reaches the target, with the number of seeds that reach it on their own. The true number lies somewhere between this budget and the one before it.

| Target | 80% | 90% | 95% | 97% |
| --- | --- | --- | --- | --- |
| Linear on pixels | 54 (4 of 5 seeds) | 270 (5 of 5 seeds) | 1,078 (5 of 5 seeds) | not reached |
| Linear on untrained transformer | 1,078 (5 of 5 seeds) | not reached | not reached | not reached |
| CNN | 54 (5 of 5 seeds) | 54 (3 of 5 seeds) | 270 (5 of 5 seeds) | 270 (3 of 5 seeds) |
| Transformer from scratch | 270 (5 of 5 seeds) | 1,078 (5 of 5 seeds) | not reached | not reached |
| Transformer, pretrained and fine-tuned | 108 (5 of 5 seeds) | 270 (5 of 5 seeds) | 1,078 (4 of 5 seeds) | not reached |
| Linear on pretrained transformer | 54 (4 of 5 seeds) | 270 (4 of 5 seeds) | not reached | not reached |

## Does pretraining help the transformer?

Difference in test accuracy from the transformer trained from scratch, in percentage points, on the same images with the same labels. The 95% interval comes from 10,000 bootstrap draws over seeds and over test images within a seed. With so few seeds these intervals are likely too narrow, and they are not adjusted for the number of comparisons.

| Labels | Fine-tuned | Linear on frozen encoder |
| --- | --- | --- |
| 11 (1%) | +28.2 (+23.8 to +32.7) | +42.5 (+36.6 to +48.8) |
| 22 (2%) | +26.9 (+21.2 to +32.1) | +37.6 (+29.8 to +44.8) |
| 54 (5%) | +14.8 (+12.2 to +17.4) | +22.4 (+18.9 to +26.1) |
| 108 (10%) | +10.7 (+7.4 to +14.1) | +14.3 (+11.8 to +16.9) |
| 270 (25%) | +3.9 (+1.8 to +6.0) | +3.3 (+1.4 to +5.1) |
| 1,078 (100%) | +1.4 (+0.1 to +2.8) | -0.9 (-2.6 to +0.8) |

Fine-tuning: better than scratch at 11, 22, 54, 108, 270, 1,078 labels.

The linear probe: better than scratch at 11, 22, 54, 108, 270 labels; not separable from scratch at 1,078 labels.

## Mask ratio

Share of patches hidden during pretraining. Test accuracy.

| Hidden | Method | 11 labels | 54 labels | 270 labels |
| --- | --- | --- | --- | --- |
| 25% | Transformer, pretrained and fine-tuned | 46.3 ± 6.8 | 71.6 ± 4.5 | 90.8 ± 1.0 |
| 50% | Transformer, pretrained and fine-tuned | 52.4 ± 4.1 | 75.4 ± 4.4 | 91.5 ± 1.1 |
| 75% | Transformer, pretrained and fine-tuned | 54.7 ± 6.2 | 75.4 ± 6.3 | 91.4 ± 1.8 |
| 25% | Linear on pretrained transformer | 58.1 ± 4.7 | 76.3 ± 4.2 | 88.1 ± 2.1 |
| 50% | Linear on pretrained transformer | 66.7 ± 5.9 | 83.0 ± 3.8 | 90.9 ± 1.4 |
| 75% | Linear on pretrained transformer | 70.3 ± 5.5 | 83.8 ± 4.0 | 91.6 ± 0.6 |

## Positional encoding

The encoder's own encoding. The pretraining decoder always gets fixed sine and cosine positions, because without them it could not know which patch to fill in. Test accuracy.

| Encoding | Method | 11 labels | 54 labels | 270 labels |
| --- | --- | --- | --- | --- |
| sincos | Transformer from scratch | 24.2 ± 1.7 | 60.6 ± 4.3 | 87.6 ± 1.1 |
| learned | Transformer from scratch | 21.3 ± 1.8 | 46.6 ± 3.5 | 79.7 ± 5.2 |
| none | Transformer from scratch | 19.6 ± 2.0 | 39.0 ± 4.3 | 59.8 ± 3.7 |
| sincos | Transformer, pretrained and fine-tuned | 52.4 ± 4.1 | 75.4 ± 4.4 | 91.5 ± 1.1 |
| learned | Transformer, pretrained and fine-tuned | 55.5 ± 7.9 | 79.6 ± 3.9 | 92.4 ± 1.5 |
| none | Transformer, pretrained and fine-tuned | 26.1 ± 4.4 | 43.2 ± 2.8 | 61.7 ± 2.9 |
| sincos | Linear on pretrained transformer | 66.7 ± 5.9 | 83.0 ± 3.8 | 90.9 ± 1.4 |
| learned | Linear on pretrained transformer | 73.2 ± 6.4 | 86.0 ± 2.7 | 92.7 ± 0.9 |
| none | Linear on pretrained transformer | 39.7 ± 4.1 | 55.3 ± 6.0 | 67.7 ± 2.0 |

## Reconstruction

Mean squared error on hidden patches of validation images, pixels scaled from -1 to 1. Guessing the mean training image is the reference; it is scored on all patches.

| Encoding | Hidden | Error | Mean image | Epoch kept |
| --- | --- | --- | --- | --- |
| sincos | 50% | 0.134 ± 0.005 | 0.293 ± 0.002 | 138 to 149 |
| sincos | 25% | 0.104 ± 0.006 | 0.293 ± 0.002 | 137 to 149 |
| sincos | 75% | 0.184 ± 0.003 | 0.293 ± 0.002 | 137 to 149 |
| learned | 50% | 0.132 ± 0.006 | 0.293 ± 0.002 | 142 to 149 |
| none | 50% | 0.165 ± 0.007 | 0.293 ± 0.002 | 141 to 147 |

## Size and speed

Median of 200 forward passes, one CPU thread.

| Model | Parameters | One image | Batch of 256 |
| --- | --- | --- | --- |
| CNN | 94,410 | 0.091 ms | 6.75 ms |
| Transformer | 68,042 | 0.187 ms | 4.88 ms |
| Linear on pixels | 650 | 0.008 ms | 0.02 ms |
