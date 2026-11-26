import pandas as pd
import pytest

from churn.data import DataValidationError, clean, validate


def test_clean_fixes_blank_total_charges(raw_df):
    df = clean(raw_df)
    assert df["TotalCharges"].isna().sum() == 0
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_clean_binary_and_target(raw_df):
    df = clean(raw_df)
    assert set(df["Churn"].unique()) == {0, 1}
    assert set(df["Partner"].unique()) <= {0, 1}
    assert abs(df["Churn"].mean() - 0.2654) < 0.001


def test_clean_is_pure(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_validate_rejects_missing_column(raw_df):
    with pytest.raises(DataValidationError, match="missing columns"):
        validate(clean(raw_df).drop(columns=["tenure"]))


def test_validate_rejects_duplicate_ids(raw_df):
    df = clean(raw_df)
    with pytest.raises(DataValidationError, match="duplicate"):
        validate(pd.concat([df, df.head(1)]))
