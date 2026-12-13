import numpy as np
import pandas as pd
import pytest

from quantfund.portfolio_risk import analyze_portfolio_risk


def make_frame(count=120, drift=0.001, volatility=0.01, offset=0):
    index = pd.date_range("2025-01-01", periods=count, freq="D", tz="UTC")
    steps = np.array([drift + volatility * np.sin(i * 1.7) for i in range(count)])
    close = 100 * np.cumprod(1 + steps) + offset
    close = pd.Series(close, index=index)
    return pd.DataFrame({
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": 10000.0,
    }, index=index)


def test_portfolio_risk_reports_long_only_metrics_and_correlations():
    result = analyze_portfolio_risk({
        "AAA": make_frame(drift=0.001, volatility=0.01),
        "BBB": make_frame(drift=0.0005, volatility=0.015, offset=20),
    }, weights={"AAA": 0.6, "BBB": 0.3}, initial_equity=50_000)
    assert result["mode"] == "historical_portfolio_risk_only"
    assert result["weights"] == {"AAA": 0.6, "BBB": 0.3}
    assert result["cash_weight_pct"] == 10.0
    assert result["gross_exposure_pct"] == 90.0
    assert result["observations"] == 119
    assert result["final_equity"] > 0
    assert result["historical_var_95_pct"] is not None
    assert result["historical_cvar_99_pct"] is not None
    assert result["correlation_matrix"]["AAA"]["BBB"] is not None
    assert result["execution_authority"] == "none"
    assert result["costs_included"] is False


def test_portfolio_risk_defaults_to_equal_weights():
    result = analyze_portfolio_risk({
        "AAA": make_frame(),
        "BBB": make_frame(offset=10),
    })
    assert result["weights"] == {"AAA": 0.5, "BBB": 0.5}


@pytest.mark.parametrize("weights", [
    {"AAA": 0.8, "BBB": 0.4},
    {"AAA": -0.2, "BBB": 0.8},
    {"AAA": 0.5},
    {"AAA": 0, "BBB": 0},
])
def test_portfolio_risk_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        analyze_portfolio_risk({"AAA": make_frame(), "BBB": make_frame(offset=10)}, weights=weights)


def test_portfolio_risk_rejects_naive_timestamps():
    frame = make_frame()
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        analyze_portfolio_risk({"AAA": frame})


def test_portfolio_risk_requires_synchronized_history():
    with pytest.raises(ValueError, match="31 synchronized"):
        analyze_portfolio_risk({
            "AAA": make_frame(120),
            "BBB": make_frame(120).iloc[-20:],
        })


def test_portfolio_risk_reports_null_correlation_for_constant_returns():
    frame = make_frame(drift=0, volatility=0)
    result = analyze_portfolio_risk({"AAA": frame})
    assert result["correlation_matrix"]["AAA"]["AAA"] is None
    assert result["sharpe_ratio_zero_risk_free"] is None


def test_portfolio_risk_rejects_boolean_equity():
    with pytest.raises(ValueError, match="numeric"):
        analyze_portfolio_risk({"AAA": make_frame()}, initial_equity=True)
