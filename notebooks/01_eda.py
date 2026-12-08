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
def _(plt, train):
    outliers = train[train["GrLivArea"] > 4000]
    plt.scatter(train["GrLivArea"], train["SalePrice"], s=10, c="blue")
    plt.scatter(outliers["GrLivArea"], outliers["SalePrice"], s=40, c="red")
    plt.xlabel("GrLivArea")
    plt.ylabel("SalePrice")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Выбросы

    На графике `GrLivArea` против `SalePrice` видно, что цена растёт с площадью, но два дома (красные точки справа внизу, площадь 4676 и 5642 кв. футов) стоят всего около 185 000 и 160 000 $. Это сильно ниже цен домов такой же площади, они ломают общую зависимость.

    Их же модель CatBoost предсказывала хуже всего: таблица худших ошибок в `notebook1.py` показала завышение примерно в три раза.

    Решение: в `notebook1.py` убраны из обучения все дома с `GrLivArea > 4000`. Побочный эффект: отфильтрованы и очень дорогие дома (около 745 000 $), которые как раз лежат на тренде. Возможный следующий эксперимент: убрать только два «подозрительных» дома.
    """)


if __name__ == "__main__":
    app.run()
