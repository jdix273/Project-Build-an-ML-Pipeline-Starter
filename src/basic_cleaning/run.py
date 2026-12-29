#!/usr/bin/env python
"""
Download the raw dataset from W&B, clean it, and save a new artifact.
"""
import argparse
import logging

import wandb
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


# DO NOT MODIFY
def go(args):

    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    # Download the input artifact.
    run = wandb.init(project="nyc_airbnb", group="cleaning", save_code=True)
    artifact_local_path = run.use_artifact(args.input_artifact).file()
    df = pd.read_csv(artifact_local_path)

    # Drop price outliers.
    min_price = args.min_price
    max_price = args.max_price
    idx = df["price"].between(min_price, max_price)
    df = df[idx].copy()

    # Convert last_review to datetime.
    df["last_review"] = pd.to_datetime(df["last_review"])

    # Step 6: TODO
    # Only implement this step when reaching Step 6:
    # Pipeline Release and Updates.
    # Add longitude and latitude filters to allow
    # test_proper_boundaries to pass.
    # ENTER CODE HERE

    # Keep properties within the expected NYC boundaries.
    idx = (
        df["longitude"].between(-74.25, -73.50)
        & df["latitude"].between(40.5, 41.2)
    )
    df = df[idx].copy()

    # Save the cleaned data.
    df.to_csv("clean_sample.csv", index=False)

    # Log the cleaned data as a new artifact.
    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file("clean_sample.csv")
    run.log_artifact(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="A very basic data cleaning"
    )

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name and version of the raw input artifact.",
        required=True,
    )

    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned output artifact.",
        required=True,
    )

    parser.add_argument(
        "--output_type",
        type=str,
        help="Artifact type for the cleaned dataset.",
        required=True,
    )

    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the cleaned dataset.",
        required=True,
    )

    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum nightly rental price to keep.",
        required=True,
    )

    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum nightly rental price to keep.",
        required=True,
    )

    args = parser.parse_args()
    go(args)
