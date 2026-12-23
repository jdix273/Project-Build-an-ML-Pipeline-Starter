import pandas as pd
import numpy as np
import scipy.stats


def test_column_names(data: pd.DataFrame) -> None:
    """Check that the columns match the expected names and order."""
    expected_columns = [
        "id",
        "name",
        "host_id",
        "host_name",
        "neighbourhood_group",
        "neighbourhood",
        "latitude",
        "longitude",
        "room_type",
        "price",
        "minimum_nights",
        "number_of_reviews",
        "last_review",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
    ]

    assert list(data.columns) == expected_columns


def test_neighborhood_names(data: pd.DataFrame) -> None:
    """Check that all five expected NYC boroughs are present."""
    known_names = [
        "Bronx",
        "Brooklyn",
        "Manhattan",
        "Queens",
        "Staten Island",
    ]

    neighborhoods = set(data["neighbourhood_group"].unique())

    assert set(known_names) == neighborhoods


def test_proper_boundaries(data: pd.DataFrame):
    """Check that all properties are within the expected NYC boundaries."""
    within_boundaries = (
        data["longitude"].between(-74.25, -73.50)
        & data["latitude"].between(40.5, 41.2)
    )

    assert np.sum(~within_boundaries) == 0


def test_similar_neigh_distrib(
    data: pd.DataFrame,
    ref_data: pd.DataFrame,
    kl_threshold: float,
) -> None:
    """Check that borough proportions are similar to the reference data."""
    dist1 = (
        data["neighbourhood_group"]
        .value_counts(normalize=True)
        .sort_index()
    )
    dist2 = (
        ref_data["neighbourhood_group"]
        .value_counts(normalize=True)
        .sort_index()
    )

    assert np.isclose(dist1.sum(), 1.0)
    assert np.isclose(dist2.sum(), 1.0)
    assert dist1.index.equals(dist2.index)

    kl_div = scipy.stats.entropy(dist1, dist2, base=2)

    assert np.isfinite(kl_div) and kl_div < kl_threshold


def test_row_count(data):
    """Check that the dataset has a reasonable number of rows."""
    assert 15000 < data.shape[0] < 1000000


def test_price_range(data, min_price, max_price):
    """Check that every price is within the configured range."""
    assert data["price"].between(min_price, max_price).all()
    