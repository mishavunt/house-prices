import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from sklearn.model_selection import train_test_split, cross_val_score, KFold
    from catboost import CatBoostRegressor, Pool
    import lightgbm as lgb
    from xgboost import XGBRegressor
    import pandas as pd
    from sklearn.metrics import mean_squared_error, root_mean_squared_error
    import numpy as np
    import matplotlib.pyplot as plt

    return (
        CatBoostRegressor,
        KFold,
        np,
        pd,
        plt,
        root_mean_squared_error,
        train_test_split,
    )


@app.cell
def _(pd):
    train = pd.read_csv("data/train.csv")
    y = train["SalePrice"]
    X=train.drop(columns=["SalePrice"])
    return X, y


@app.cell
def _(X):
    X.dtypes


@app.cell
def _(X):
    categorical = X.select_dtypes(exclude=["int64", "float64"]).columns
    categorical = list(categorical)
    return (categorical,)


@app.cell
def _(X, categorical):
    X[categorical] = X[categorical].fillna("None")


@app.cell
def _(X, np, train_test_split, y):
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp,test_size=0.25, shuffle=True, random_state=42)

    y_train_log = np.log1p(y_train)

    # after scatter plot and SHAT we decide to split like this
    mask = X_train["GrLivArea"] < 4000
    X_train = X_train[mask]
    y_train_log = y_train_log[mask]
    return X_train, X_val, mask, y_train, y_train_log, y_val


@app.cell
def _(
    CatBoostRegressor,
    KFold,
    X_train,
    X_val,
    categorical,
    np,
    pd,
    root_mean_squared_error,
    y_train_log,
    y_val,
):
    oof = pd.Series(0.0, index=X_train.index)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_rmse1 = []
    for tr_idx, va_idx in kf.split(X_train):
        model = CatBoostRegressor(
            learning_rate=0.05, iterations=4000, depth=5,
            cat_features=categorical, verbose=False, random_seed=42,
        )
        model.fit(
            X_train.iloc[tr_idx], y_train_log.iloc[tr_idx],
            eval_set=(X_val, np.log1p(y_val)),
            early_stopping_rounds=150,
        )
        pred = model.predict(X_train.iloc[va_idx])
        oof.iloc[va_idx] = pred
        fold_rmse1.append(root_mean_squared_error(y_train_log.iloc[va_idx], pred))
        print(f"Num trees: {model.best_iteration_}")
    return fold_rmse1, oof


@app.cell
def _(fold_rmse1, np):
    print("RMSE по фолдам:", fold_rmse1)
    print(f"среднее: {np.mean(fold_rmse1):.5f} +- {np.std(fold_rmse1):.5f}")


@app.cell
def _(y_train_log):
    print(y_train_log.std())


@app.cell
def _(oof, root_mean_squared_error, y_train_log):
    print((oof==0).sum())
    print(root_mean_squared_error(y_train_log, oof))


@app.cell
def _(oof, y_train_log):
    errors = y_train_log - oof
    worst = errors.abs().sort_values(ascending=False).head(10).index
    worst
    return errors, worst


@app.cell
def _(X_train, errors, np, oof, worst, y_train):
    result = X_train.loc[worst, ["GrLivArea", "OverallQual", "Neighborhood"]]
    result["real price"] = y_train.loc[worst].round()
    result["pred price"] = np.expm1(oof.loc[worst]).round()
    result["errors"] = errors.loc[worst].round(3)
    result


@app.cell
def _():
    # cbr = CatBoostRegressor(
    #     learning_rate=0.05, iterations=4000, depth=5,
    #     cat_features=categorical, verbose=False, random_seed=42,
    # )
    # cbr.fit(
    #     X_train, y_train_log,
    #     eval_set=(X_val, np.log1p(y_val)),
    #     early_stopping_rounds=150,
    # )
    return


@app.cell
def _():
    # SHAP

    # row = X_train.loc[[1298]]

    # pool = Pool(row, cat_features=categorical)
    # sv = cbr.get_feature_importance(pool, type="ShapValues")
    # contrib = pd.Series(sv[0, :-1], index=cbr.feature_names_)
    # base = sv[0, -1]
    # print("база:", base, " сумма вкладов:", contrib.sum())
    # print("база + вклады:", base + contrib.sum())
    # print("предсказание модели:", cbr.predict(row)[0])
    # contrib.sort_values(key=lambda s: s.abs(), ascending=False).head(10)
    return


@app.cell
def _(X_train, mask, plt, y_train):
    plt.scatter(X_train["GrLivArea"], y_train[mask], s=10, c="red")
    plt.xlabel("GrLivArea")
    plt.ylabel("SalePrice")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
