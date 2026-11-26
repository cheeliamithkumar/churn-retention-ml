import numpy as np

from churn.evaluate import Economics, best_threshold, campaign_profit, lift_table

ECON = Economics(offer_cost=10.0, offer_success_rate=0.5, clv_months=10)


def test_profit_hand_computed():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    mc = np.array([100.0, 100.0, 100.0, 100.0])
    # targets first two: churner saves 0.5*10*100 - 10 = 490; non-churner -10
    assert campaign_profit(y, p, mc, 0.5, ECON) == 480.0


def test_target_nobody_is_zero():
    y = np.array([1, 0])
    assert campaign_profit(y, np.array([0.3, 0.2]), np.array([50.0, 50.0]), 0.99, ECON) == 0.0


def test_best_threshold_separates_perfect_scores():
    y = np.array([1] * 50 + [0] * 50)
    p = np.r_[np.full(50, 0.9), np.full(50, 0.1)]
    t, profit = best_threshold(y, p, np.full(100, 100.0), ECON)
    assert 0.1 < t <= 0.9
    assert profit == 50 * 490


def test_lift_table_top_decile_has_highest_rate():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    y = (rng.uniform(size=1000) < p).astype(int)
    lt = lift_table(y, p)
    assert lt["churn_rate"].iloc[0] > lt["churn_rate"].iloc[-1]
    assert abs(lt["cum_capture"].iloc[-1] - 1.0) < 1e-9
