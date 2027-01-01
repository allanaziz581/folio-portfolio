# labelbudget

How many labelled images does a model need to reach a given accuracy, and does self-supervised pretraining lower that number?

A small vision transformer learns to fill in hidden parts of unlabelled images, then is trained on 1% to 100% of the labels. It is compared with the same transformer without pretraining, a small convolutional network (CNN), and a linear model on raw pixels. The data is the digits set that ships with scikit-learn: 1,797 images of 8x8 pixels. Nothing is downloaded.

## Run it

Needs [uv](https://docs.astral.sh/uv/). It runs on a CPU.

```
uv sync
uv run pytest
uv run python -m labelbudget.run configs/full.toml
uv run python bench/report.py
```

The third command runs five processes for a few minutes and writes CSV files to `results/`. The fourth turns them into RESULTS.md. `configs/quick.toml` is a version that takes seconds, to check that everything runs.

## How it works

- **Budgets contain each other.** Labels are bought in a fixed order, one of every digit at a time, so the 5% budget is the 2% budget plus more. Every model gets the same images.
- **The test set opens once.** Each seed trains all of its models first. The test data then opens one time, and a second attempt raises an error. Early stopping and learning rates use validation data, with two learning rates tried for every method.
- **The transformer is written from basic layers.** Patches, attention, and positions are in [models.py](labelbudget/models.py). Tests compare the attention with two of PyTorch's own versions.
- **Pretraining sees no labels.** Half of the patches are removed before the encoder runs, and a small decoder predicts their pixels. It trains on the training images only; validation images decide which epoch to keep.
- **Differences are paired.** Pretrained and untrained models are compared on the same test images, with bootstrap intervals over seeds and images.

## Results

Pretraining helps this transformer, and most when labels are few. With 54 labels it goes from 60.6% to 75.4% after fine-tuning, or to 83.0% with only a linear layer on the frozen encoder. With all 1,078 labels the gain from fine-tuning is 1.4 points, and the frozen encoder gives none.

It is still not the model to pick here. The CNN has the highest mean accuracy at every budget except the smallest, and reaches 90% with 54 labels, where the fine-tuned transformer needs 270. A linear model on raw pixels also beats the fine-tuned transformer at every budget below 100%.

Full tables, with the effect of the mask ratio and the positional encoding, are in [RESULTS.md](RESULTS.md).

## Limits

- The dataset is tiny and easy. None of this says what happens with large images or large models.
- The same people's handwriting is in the training and test sets, and the data does not say who wrote what. Accuracy on a new writer would likely be lower.
- The validation set has 359 labels at every budget. They choose the learning rate and when to stop, so a 1% budget in practice costs more than 11 labels.
- Five seeds are few. The intervals are likely too narrow, and budgets between those tried were not tested.
- The fixed positional encoding was chosen because it gave the transformer without pretraining better validation accuracy than a learned one. The pretrained transformer does slightly better with the learned one.
- No data augmentation, and only two learning rates for each method. More tuning could change the order.
