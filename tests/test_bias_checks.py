import pandas as pd
import pytest

from equity_alpha_lab.bias_checks import assert_no_feature_label_overlap, validate_embargo


def test_feature_label_overlap_rejected():
    with pytest.raises(ValueError):
        assert_no_feature_label_overlap(["momentum_21", "label"])


def test_validate_embargo_passes():
    train = pd.DataFrame({"date": pd.to_datetime(["2021-12-31"])})
    test = pd.DataFrame({"date": pd.to_datetime(["2022-01-15"])})
    result = validate_embargo(train, test, embargo_days=10)
    assert result["passed"] is True
