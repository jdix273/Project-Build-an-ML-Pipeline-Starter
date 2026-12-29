#!/usr/bin/env python
"""Train and export a Random Forest rental price model."""

import argparse
import json
import logging
import os
import shutil

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow.sklearn
import numpy as np
import pandas as pd
import wandb

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)-15s %(message)s",
)
logger = logging.getLogger()


def delta_date_feature(dates):
    """Calculate days between each review and the latest date in its batch."""
    dates = pd.DataFrame(dates).apply(pd.to_datetime)
    return dates.apply(
        lambda column: (column.max() - column).dt.days
    ).to_numpy()


def flatten_text(values):
    """Convert a single text column into a one-dimensional array."""
    return np.asarray(values).ravel()


def get_inference_pipeline(rf_config, max_tfidf_features):
    """Build preprocessing and regression steps."""
    ordinal_categorical = ["room_type"]
    non_ordinal_categorical = ["neighbourhood_group"]

    ordinal_preprocessor = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    non_ordinal_categorical_preproc = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        ),
    )

    numeric_columns = [
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
        "longitude",
        "latitude",
    ]

    numeric_preprocessor = SimpleImputer(
        strategy="constant",
        fill_value=0,
    )

    date_preprocessor = make_pipeline(
        SimpleImputer(
            strategy="constant",
            fill_value="2010-01-01",
        ),
        FunctionTransformer(
            delta_date_feature,
            check_inverse=False,
            validate=False,
        ),
    )

    text_preprocessor = make_pipeline(
        SimpleImputer(
            strategy="constant",
            fill_value="",
        ),
        FunctionTransformer(
            flatten_text,
            validate=False,
        ),
        TfidfVectorizer(
            max_features=max_tfidf_features,
            stop_words="english",
        ),
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ordinal_cat",
                ordinal_preprocessor,
                ordinal_categorical,
            ),
            (
                "non_ordinal_cat",
                non_ordinal_categorical_preproc,
                non_ordinal_categorical,
            ),
            (
                "impute_zero",
                numeric_preprocessor,
                numeric_columns,
            ),
            (
                "transform_date",
                date_preprocessor,
                ["last_review"],
            ),
            (
                "transform_name",
                text_preprocessor,
                ["name"],
            ),
        ],
        remainder="drop",
    )

    sk_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("random_forest", RandomForestRegressor(**rf_config)),
        ]
    )

    feature_groups = [
        ("ordinal_cat", ordinal_categorical),
        ("non_ordinal_cat", non_ordinal_categorical),
        ("impute_zero", numeric_columns),
        ("transform_date", ["last_review"]),
        ("transform_name", ["name"]),
    ]

    return sk_pipe, feature_groups


def plot_feature_importance(pipe, feature_groups):
    """Group encoded feature importances under their original columns."""
    importances = pipe["random_forest"].feature_importances_
    output_indices = pipe["preprocessor"].output_indices_

    names = []
    values = []

    for transformer_name, columns in feature_groups:
        group_values = importances[output_indices[transformer_name]]

        if len(columns) == 1:
            names.append(columns[0])
            values.append(group_values.sum())
        else:
            names.extend(columns)
            values.extend(group_values)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(names, values)
    ax.set_ylabel("Feature importance")
    ax.tick_params(axis="x", labelrotation=90)
    fig.tight_layout()
    return fig


def go(args):
    """Train on training data and evaluate on validation data."""
    with wandb.init(job_type="train_random_forest") as run:
        run.config.update(vars(args))

        with open(args.rf_config, encoding="utf-8") as file:
            rf_config = json.load(file)

        rf_config["random_state"] = args.random_seed
        run.config.update(rf_config)

        local_path = run.use_artifact(args.trainval_artifact).file()
        X = pd.read_csv(local_path)
        y = X.pop("price")

        stratify = (
            None
            if args.stratify_by.lower() == "none"
            else X[args.stratify_by]
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=args.val_size,
            random_state=args.random_seed,
            stratify=stratify,
        )

        sk_pipe, feature_groups = get_inference_pipeline(
            rf_config,
            args.max_tfidf_features,
        )

        logger.info("Fitting the pipeline")
        sk_pipe.fit(X_train, y_train)

        logger.info("Evaluating on validation data")
        predictions = sk_pipe.predict(X_val)
        r_squared = sk_pipe.score(X_val, y_val)
        mae = mean_absolute_error(y_val, predictions)

        logger.info("Validation R2: %.4f", r_squared)
        logger.info("Validation MAE: %.4f", mae)

        run.summary["r2"] = r_squared
        run.summary["mae"] = mae

        export_path = "random_forest_dir"
        if os.path.exists(export_path):
            shutil.rmtree(export_path)

        mlflow.sklearn.save_model(
            sk_model=sk_pipe,
            path=export_path,
            input_example=X_train.iloc[:5],
        )

        artifact = wandb.Artifact(
            args.output_artifact,
            type="model_export",
            description="Trained Random Forest inference pipeline",
            metadata=rf_config,
        )
        artifact.add_dir(export_path)
        run.log_artifact(artifact).wait()

        figure = plot_feature_importance(
            sk_pipe,
            feature_groups,
        )
        run.log({"feature_importance": wandb.Image(figure)})
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a Random Forest rental price model"
    )

    parser.add_argument(
        "--trainval_artifact",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--val_size",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--stratify_by",
        type=str,
        default="none",
    )
    parser.add_argument(
        "--rf_config",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--max_tfidf_features",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        required=True,
    )

    go(parser.parse_args())
