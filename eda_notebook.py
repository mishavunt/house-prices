import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from sklearn.model_selection import train_test_split, cross_val_score, KFold
    import pandas as pd
    from sklearn.metrics import mean_squared_error, root_mean_squared_error
    import numpy as np
    import matplotlib.pyplot as plt

    return np, pd, plt


@app.cell
def _(pd):
    train = pd.read_csv("data/train.csv")
    return (train,)


@app.cell
def _(train):
    train.shape


@app.cell
def _(train):
    train.head()


@app.cell
def _(train):
    train.dtypes.value_counts()


@app.cell
def _(train):
    train["SalePrice"].describe()


@app.cell
def _(np, plt, train):
    fig, axes = plt.subplots(1, 2, figsize=(15,5))
    axes[0].hist(train["SalePrice"], bins=50)
    axes[0].set_title("Sale Price")
    axes[1].hist(np.log1p(train["SalePrice"]), bins=50)
    axes[1].set_title("Log(1+p) Sale Price")


@app.cell
def _(pd, train):
    missing = train.isna().sum() 
    missing = missing[missing > 0].sort_values(ascending=False)
    missing_df = pd.DataFrame({
        "count": missing,
        "percent": (missing / len(train) * 100).round(1)
    })
    missing_df


@app.cell
def _(train):
    numeric = train.select_dtypes(include=["int64", "float64"])
    corr = numeric.corr()["SalePrice"].drop("SalePrice").sort_values(ascending=False)
    corr
    return (numeric,)


@app.cell
def _(numeric):
    numeric.corr()["GarageCars"]["GarageArea"]


@app.cell
def _(train):
    clean = train[train["GrLivArea"] < 4000]
    clean["GrLivArea"].corr(clean["SalePrice"])


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
