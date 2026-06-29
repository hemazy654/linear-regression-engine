import numpy as np

from linreg import LinearRegression


def test_recovers_known_line():
    rng = np.random.default_rng(0)
    X = rng.uniform(-5, 5, (400, 2))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 7.0 + rng.normal(0, 0.05, 400)

    for method in ("normal", "gradient"):
        kw = dict(method=method)
        if method == "gradient":
            kw.update(lr=0.05, epochs=5000)
        m = LinearRegression(**kw).fit(X, y)
        assert m.score(X, y) > 0.99
        assert abs(m.coef_[0] - 3.0) < 0.1
        assert abs(m.coef_[1] + 2.0) < 0.1
        assert abs(m.intercept_ - 7.0) < 0.1
