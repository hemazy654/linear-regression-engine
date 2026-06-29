"""Predict house prices with the from-scratch linear regression engine.

Uses a synthetic but realistic housing dataset (price driven by size, bedrooms,
age and distance-to-city with noise) so it runs with zero downloads, and
compares the gradient-descent solver against the exact normal equation.

    python predict_housing.py
    python predict_housing.py --method normal
"""
import argparse

import numpy as np

from linreg import LinearRegression

FEATURES = ["size_sqft", "bedrooms", "age_years", "dist_km"]


def make_housing(n=500, seed=3):
    rng = np.random.default_rng(seed)
    size = rng.uniform(600, 3500, n)
    beds = rng.integers(1, 6, n)
    age = rng.uniform(0, 60, n)
    dist = rng.uniform(1, 30, n)
    # "True" pricing relationship + noise.
    price = (120 * size + 9_000 * beds - 750 * age - 3_000 * dist
             + 35_000 + rng.normal(0, 15_000, n))
    X = np.c_[size, beds, age, dist]
    return X, price


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["gradient", "normal"], default="gradient")
    args = ap.parse_args()

    X, y = make_housing()
    # Standardise features for gradient descent; keep raw copies for reporting.
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    cut = int(0.8 * len(X))
    Xtr, Xte, ytr, yte = Xs[:cut], Xs[cut:], y[:cut], y[cut:]

    model = LinearRegression(method=args.method, lr=0.1, epochs=3000).fit(Xtr, ytr)
    rep = model.report(Xte, yte, FEATURES)

    print(f"solver: {args.method}")
    print(f"R²={rep['r2']:.4f}   adj R²={rep['adj_r2']:.4f}   "
          f"RMSE=${rep['rmse']:,.0f}   MAE=${rep['mae']:,.0f}\n")
    print("standardised coefficients (impact per std-dev):")
    for name, w in sorted(rep["coefficients"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:11s} {w:+12,.0f}")


if __name__ == "__main__":
    main()
