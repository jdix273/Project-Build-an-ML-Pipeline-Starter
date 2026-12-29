# NYC Rental Price Pipeline

This project builds a reusable pipeline to estimate nightly rental
prices in New York City. It downloads data, cleans it, checks its
quality, splits it, and trains a Random Forest model.

## Project Links

GitHub repository:
https://github.com/jdix273/Project-Build-an-ML-Pipeline-Starter

Weights & Biases project:
https://wandb.ai/jdix273-western-governors-university/nyc_airbnb

Releases:
https://github.com/jdix273/Project-Build-an-ML-Pipeline-Starter/releases

## Pipeline Steps

1. Download the sample and upload it to W&B.
2. Keep prices between the configured minimum and maximum.
3. Convert review dates and remove locations outside NYC boundaries.
4. Run six data quality tests.
5. Split the data into training/validation and test datasets.
6. Fit the preprocessing and Random Forest pipeline.
7. Save the model, validation metrics, and feature importance in W&B.

The held-out model test is run separately after selecting a model
and assigning its artifact the prod alias.

## Shared Environment Setup

The final release was verified using Python 3.10.13 in the Udacity
workspace. Pipeline steps use one shared Python environment to
reduce storage use.

The original Conda files are retained from the starter, but they
are not used when running with --env-manager=local.

From the repository root, install the dependencies:

```bash
python -m pip install --no-cache-dir \
  "numpy==2.0.2" \
  "pandas==2.2.2" \
  "scikit-learn==1.5.1" \
  "pytest==8.3.2" \
  "mlflow==3.3.2" \
  "wandb==0.24.0" \
  "hydra-core==1.3.2" \
  "matplotlib==3.10.6" \
  "typing_extensions>=4.15" \
  scipy
```

Install the project's helper package:

```bash
python -m pip install --no-cache-dir --no-deps -e ./components
```

Sign in to W&B:

```bash
wandb login
```

Enter your own API key at the prompt. Credentials are not included
in this repository.

## Running the Pipeline

Run all standard steps:

```bash
mlflow run . --env-manager=local
```

Run selected steps:

```bash
mlflow run . --env-manager=local -P steps=basic_cleaning,data_check
```

Configuration values are stored in config.yaml. Hydra overrides
can change them for a specific run.

## Hyperparameter Search

I compared four combinations of maximum depth and number of trees:

```bash
mlflow run . --env-manager=local \
  -P steps=train_random_forest \
  -P hydra_options="modeling.random_forest.max_depth=10,50 modeling.random_forest.n_estimators=100,200 -m"
```

The original model, proud-grass-6, had a lower validation MAE than
these four runs. Its settings remain the defaults: 100 trees and
a maximum depth of 15.

Its artifact, random_forest_export:v0, was assigned the prod alias.

## Results

For the selected model trained on sample 1:

| Evaluation | MAE | R² |
|---|---:|---:|
| Validation | 34.1276 | 0.5519 |
| Held-out test | 33.8477 | 0.5641 |

MAE is measured in dollars per night. The similar validation and
test results did not show a substantial performance drop on the
held-out test set.

After the geographic filter was added, the model trained on sample 2
achieved a validation MAE of 32.4150 and R² of 0.5799. These are
validation results for a different data sample, not a new held-out
test result for the original model.

## Data Quality Checks

The six tests check:

- Column names and order.
- Expected borough names.
- Geographic boundaries.
- Borough distribution compared with the reference artifact.
- A reasonable row count.
- Prices within the configured range.

The reference alias remains on the original cleaned sample so
later samples can be compared against it.

## Releases and New Data

Release 1.0.0 failed the geographic-boundary test on sample2.csv.
The test found one location outside the expected NYC boundaries.

Release 1.0.1 adds a cleaning filter for those boundaries and uses
the shared environment. The published release completed all six
data checks, data splitting, and model training on sample 2.

After installing the shared dependencies and helper package, run:

```bash
mlflow run \
  https://github.com/jdix273/Project-Build-an-ML-Pipeline-Starter.git \
  -v 1.0.1 \
  --env-manager=local \
  -P hydra_options="etl.sample='sample2.csv'"
```

## Artifacts and Lineage

W&B stores the raw sample, cleaned sample, training/validation
dataset, test dataset, and exported model.

The model artifact's Lineage tab shows the data and runs that
produced it. Artifact versions preserve earlier results when
the latest aliases move to newer datasets.

## Future Improvements

I would explore more text features, compare other regression models,
and check errors separately by borough and room type. I would also
make review-date features use a fixed training reference date so
predictions do not depend on the other records in an inference batch.

## Credits

This project uses Udacity's starter repository and provided pipeline
components. The original license is included in LICENSE.txt.