# Linear Regression Engine

Linear regression implemented from scratch in NumPy, with **two solvers** and
the **diagnostics that actually matter** for judging a regression — not just a
single accuracy number.

## Two ways to fit

| Solver | How | When |
| --- | --- | --- |
| **Gradient descent** | iterative optimisation of MSE | scales to many features; shows the learning curve |
| **Normal equation** | closed-form `θ = (XᵀX + λI)⁻¹Xᵀy` | exact, instant on small/medium data |

Both support an optional **ridge (L2)** penalty.

## Diagnostics

`model.report(X, y, feature_names)` returns **R²**, **adjusted R²**, **RMSE**,
**MAE**, the intercept, and per-feature coefficients — everything you need to
explain *why* a prediction is what it is.

## Run it

```bash
pip install -r requirements.txt

python predict_housing.py                 # gradient-descent solver
python predict_housing.py --method normal # exact closed form
```

Example output:

```
solver: gradient
R²=0.9613   adj R²=0.9601   RMSE=$15,902   MAE=$12,740

standardised coefficients (impact per std-dev):
  size_sqft       +98,231
  bedrooms        +12,604
  age_years       -13,985
  dist_km          -8,470
```

## Layout

```
linreg/model.py       LinearRegression — solvers + diagnostics
predict_housing.py    synthetic housing demo
tests/                recovers a known linear relationship to <0.1 error
```

## License

MIT
