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
    import optuna

    return (
        CatBoostRegressor,
        KFold,
        XGBRegressor,
        lgb,
        np,
        optuna,
        pd,
        plt,
        root_mean_squared_error,
        train_test_split,
    )


@app.cell
def _(pd):
    train = pd.read_csv("data/train.csv")
    y = train["SalePrice"]
    X=train.drop(columns=["SalePrice", "Id"])
    return X, train, y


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
    return X_test, X_train, X_val, y_test, y_train, y_train_log, y_val


@app.cell
def _(X_train, plt, y_train):
    plt.scatter(X_train["GrLivArea"], y_train, s=10, c="red")
    plt.xlabel("GrLivArea")
    plt.ylabel("SalePrice")


@app.cell
def _(X_train, X_val, y_train_log, y_val):
    # after scatter plot and SHAT we decide to split like this
    mask = X_train["GrLivArea"] < 4000
    X_train_mask = X_train[mask]
    y_train_log_mask = y_train_log[mask]
    mask_val = X_val["GrLivArea"] < 4000
    X_val_mask = X_val[mask_val]
    y_val_mask = y_val[mask_val]
    return X_train_mask, X_val_mask, mask, y_train_log_mask, y_val_mask


@app.cell
def _(X, X_train_mask, X_val_mask):
    X_sf = X.copy()
    X_sf["TotalSF"] = X_sf["1stFlrSF"] + X_sf["2ndFlrSF"] + X_sf["TotalBsmtSF"]
    X_sf = X_sf.drop(columns=["1stFlrSF", "2ndFlrSF", "TotalBsmtSF"])

    X_train_sf = X_sf.loc[X_train_mask.index]
    X_val_sf = X_sf.loc[X_val_mask.index]
    return X_train_sf, X_val_sf


@app.cell
def _(
    CatBoostRegressor,
    KFold,
    X_train_mask,
    X_train_sf,
    X_val_mask,
    X_val_sf,
    categorical,
    np,
    pd,
    root_mean_squared_error,
    y_train_log_mask,
    y_val_mask,
):
    oof_cat = pd.Series(0.0, index=X_train_mask.index)
    oof_sf = pd.Series(0.0, index=X_train_sf.index)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_rmse_cat = []
    fold_rmse_cat_sf = []
    print("---------------------------")
    for tr_idx, va_idx in kf.split(X_train_mask):
        model = CatBoostRegressor(
            learning_rate=0.05, iterations=4000, depth=5,
            cat_features=categorical, verbose=False, random_seed=42,
        )
        model.fit(
            X_train_mask.iloc[tr_idx], y_train_log_mask.iloc[tr_idx],
            eval_set=(X_val_mask, np.log1p(y_val_mask)),
            early_stopping_rounds=150,
        )
        pred = model.predict(X_train_mask.iloc[va_idx])
        oof_cat.iloc[va_idx] = pred
        fold_rmse_cat.append(root_mean_squared_error(y_train_log_mask.iloc[va_idx], pred))
        print(f"Num trees def: {model.best_iteration_}")

        model_sf = CatBoostRegressor(
            learning_rate=0.05, iterations=4000, depth=5,
            cat_features=categorical, verbose=False, random_seed=42,
        )
        model_sf.fit(
            X_train_sf.iloc[tr_idx], y_train_log_mask.iloc[tr_idx],
            eval_set=(X_val_sf, np.log1p(y_val_mask)),
            early_stopping_rounds=150,
        )
        pred = model_sf.predict(X_train_sf.iloc[va_idx])
        oof_sf.iloc[va_idx] = pred
        fold_rmse_cat_sf.append(root_mean_squared_error(y_train_log_mask.iloc[va_idx], pred))
        print(f"Num trees sf: {model_sf.best_iteration_}")
        print("---------------------------")
    return fold_rmse_cat, fold_rmse_cat_sf, kf, oof_cat


@app.cell
def _(fold_rmse_cat, np):
    print("RMSE по фолдам:", fold_rmse_cat)
    print(f"среднее: {np.mean(fold_rmse_cat):.5f} +- {np.std(fold_rmse_cat):.5f}")


@app.cell
def _(fold_rmse_cat_sf, np):
    print("RMSE по фолдам:", fold_rmse_cat_sf)
    print(f"среднее: {np.mean(fold_rmse_cat_sf):.5f} +- {np.std(fold_rmse_cat_sf):.5f}")


@app.cell
def _(fold_rmse_cat, fold_rmse_cat_sf, pd):
    pd.DataFrame({
        "base": pd.Series(fold_rmse_cat).round(5),
        "sf": pd.Series(fold_rmse_cat_sf).round(5),
        "total_diff": (pd.Series(fold_rmse_cat)-pd.Series(fold_rmse_cat_sf)).round(5)
    })


@app.cell
def _(y_train_log_mask):
    print(y_train_log_mask.std())


@app.cell
def _(np, oof_cat, root_mean_squared_error, y_train_log_mask):
    print((oof_cat==0).sum())
    print(root_mean_squared_error(y_train_log_mask, oof_cat))
    print(root_mean_squared_error(np.expm1(oof_cat), np.expm1(y_train_log_mask)))


@app.cell
def _(oof_cat, y_train_log_mask):
    errors = y_train_log_mask - oof_cat
    worst = errors.abs().sort_values(ascending=False).head(10).index
    worst
    return errors, worst


@app.cell
def _(X_train_mask, errors, np, oof_cat, worst, y_train):
    result = X_train_mask.loc[worst, ["GrLivArea", "OverallQual", "Neighborhood"]]
    result["real price"] = y_train.loc[worst].round()
    result["pred price"] = np.expm1(oof_cat.loc[worst]).round()
    result["errors"] = errors.loc[worst].round(3)
    result


@app.cell
def _():
    # cbr = CatBoostRegressor(
    #     learning_rate=0.05, iterations=4000, depth=5,
    #     cat_features=categorical, verbose=False, random_seed=42,
    # )
    # cbr.fit(
    #     X_train_mask, y_train_log_mask,
    #     eval_set=(X_val_mask, np.log1p(y_val_mask)),
    #     early_stopping_rounds=150,
    # )
    return


@app.cell
def _():
    # SHAP

    # row = X_train_mask.loc[[1298]]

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
def _(X_train_mask, mask, plt, y_train):
    plt.scatter(X_train_mask["GrLivArea"], y_train[mask], s=10, c="red")
    plt.xlabel("GrLivArea")
    plt.ylabel("SalePrice")


@app.cell
def _(X, X_train_mask, X_val_mask, categorical, np, y_val_mask):
    Xc = X.copy()
    Xc[categorical] = Xc[categorical].astype("category")

    Xc_train = Xc.loc[X_train_mask.index]
    Xc_val = Xc.loc[X_val_mask.index]
    y_val_log = np.log1p(y_val_mask)
    return Xc_train, Xc_val, y_val_log


@app.cell
def _(
    KFold,
    Xc_train,
    Xc_val,
    lgb,
    pd,
    root_mean_squared_error,
    y_train_log_mask,
    y_val_log,
):
    kf_light = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_light = pd.Series(0.0, index=Xc_train.index)
    fold_rmse_light = []
    for tr_idx_light, va_idx_light in kf_light.split(Xc_train):
        light = lgb.LGBMRegressor(
            learning_rate=0.05, n_estimators=4000, num_leaves=31,
            reg_lambda=2, subsample=0.9, verbose=-1, subsample_freq=1,
            random_state=42
        )
        light.fit(
            Xc_train.iloc[tr_idx_light], y_train_log_mask.iloc[tr_idx_light],
            eval_set=[(Xc_val, y_val_log)],
            callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        pred_light = light.predict(Xc_train.iloc[va_idx_light])
        oof_light.iloc[va_idx_light] = pred_light
        fold_rmse_light.append(root_mean_squared_error(y_train_log_mask.iloc[va_idx_light], pred_light))
        print(f"Num trees: {light.best_iteration_}")
    return fold_rmse_light, oof_light


@app.cell
def _(fold_rmse_light, np):
    print(fold_rmse_light)
    print(f"{np.mean(fold_rmse_light):.3f} +- {np.std(fold_rmse_light):.3f}")


@app.cell
def _(oof_light, root_mean_squared_error, y_train_log_mask):
    print(root_mean_squared_error(oof_light, y_train_log_mask))


@app.cell
def _(np, oof_light, root_mean_squared_error, y_train_log_mask):
    print(root_mean_squared_error(np.expm1(oof_light), np.expm1(y_train_log_mask)))


@app.cell
def _(XGBRegressor):
    XGBRegressor().get_params()


@app.cell
def _(
    KFold,
    XGBRegressor,
    Xc_train,
    Xc_val,
    pd,
    root_mean_squared_error,
    y_train_log_mask,
    y_val_log,
):
    kf_xgboost = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_xgb = pd.Series(0.0, index=Xc_train.index)
    fold_rmse_xgb = []
    for tr_idx_xg, va_idx_xg in kf_xgboost.split(Xc_train):
        xgb = XGBRegressor(
            learning_rate=0.05, n_estimators=4000, early_stopping_rounds=150,
            enable_categorical=True, tree_method="hist", subsample=0.9, max_depth=5,
            reg_lambda=2, random_state=42
        )
        xgb.fit(
            Xc_train.iloc[tr_idx_xg], y_train_log_mask.iloc[tr_idx_xg],
            eval_set=[(Xc_val, y_val_log)], verbose=False
        )
        pred_xgb = xgb.predict(Xc_train.iloc[va_idx_xg])
        oof_xgb.iloc[va_idx_xg] = pred_xgb
        fold_rmse_xgb.append(root_mean_squared_error(y_train_log_mask.iloc[va_idx_xg], pred_xgb))
        print(f"Num trees: {xgb.best_iteration + 1}")
    return fold_rmse_xgb, oof_xgb


@app.cell
def _(fold_rmse_xgb, np, oof_xgb, root_mean_squared_error, y_train_log_mask):
    print(fold_rmse_xgb)
    print(f"{np.mean(fold_rmse_xgb):.3f} +- {np.std(fold_rmse_xgb):.3f}")
    print(root_mean_squared_error(np.expm1(oof_xgb), np.expm1(y_train_log_mask)))
    print(root_mean_squared_error(oof_xgb, y_train_log_mask))


@app.cell
def _(fold_rmse_cat, fold_rmse_light, fold_rmse_xgb, pd):
    res_arr = pd.DataFrame({
        "catboost": fold_rmse_cat,
        "lightgbm": fold_rmse_light,
        "xgboost": fold_rmse_xgb
    })
    res_arr


@app.cell
def _(fold_rmse_cat, fold_rmse_light, fold_rmse_xgb, np, pd):
    res = pd.DataFrame({
        "catboost": np.mean(fold_rmse_cat),
        "lightgbm": np.mean(fold_rmse_light),
        "xgboost": np.mean(fold_rmse_xgb),
    }, index=[1])
    return (res,)


@app.cell
def _(res):
    res


@app.cell
def _():
    # model = CatBoostRegressor(
    #         learning_rate=0.05, iterations=4000, depth=5,
    #         cat_features=categorical, verbose=False, random_seed=42,
    #     )
    return


@app.cell
def _(
    CatBoostRegressor,
    X_train_mask,
    X_val_mask,
    categorical,
    kf,
    np,
    optuna,
    root_mean_squared_error,
    y_train_log_mask,
    y_val_mask,
):
    def objective(trial):
        params ={
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5, log=True)
        }
        scores = []
        for tr, va in kf.split(X_train_mask):
            model = CatBoostRegressor(
                learning_rate=0.1, iterations=2000, cat_features=categorical,
                verbose=False, random_seed=42, thread_count=4,
                **params
            )
            model.fit(
                X_train_mask.iloc[tr], y_train_log_mask.iloc[tr],
                eval_set=(X_val_mask, np.log1p(y_val_mask)),
                early_stopping_rounds=100
            )
            pred = model.predict(X_train_mask.iloc[va])
            scores.append(root_mean_squared_error(y_train_log_mask.iloc[va], pred))
        return np.mean(scores)

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective,n_trials=20)
    return (study,)


@app.cell
def _(study):
    study.best_value, study.best_params


@app.cell
def _(
    oof_cat,
    oof_light,
    oof_xgb,
    pd,
    root_mean_squared_error,
    y_train_log_mask,
):
    oof_mean = (oof_cat+oof_light+oof_xgb) / 3

    pd.Series({
        "cat": root_mean_squared_error(y_train_log_mask, oof_cat),
        "xgb": root_mean_squared_error(y_train_log_mask, oof_xgb),
        "light": root_mean_squared_error(y_train_log_mask, oof_light),
        "mean": root_mean_squared_error(y_train_log_mask, oof_mean)
    })


@app.cell
def _(oof_cat, oof_light, oof_xgb, pd, y_train_log_mask):
    errors_df=pd.DataFrame({
        "cat": y_train_log_mask - oof_cat,
        "xgb": y_train_log_mask - oof_xgb,
        "light": y_train_log_mask - oof_light
    })

    errors_df.corr()


@app.cell
def _(X_train, X_val, y_train):
    print(X_train[X_train["GrLivArea"] >= 4000].index)
    print(X_val[X_val["GrLivArea"] >= 4000].index)
    print(y_train.loc[523])
    print(y_train.loc[1298])
    print(y_train.loc[1182])


@app.cell
def _(X_train, y_train, y_train_log):
    bad = [523, 1298]
    X_train2 = X_train.drop(index=bad)
    y_train_log2 = y_train_log.drop(index=bad)
    print(len(X_train), len(X_train2), len(y_train), len(y_train_log2))
    return X_train2, y_train_log2


@app.cell
def _(
    CatBoostRegressor,
    X_train2,
    X_val,
    categorical,
    kf,
    np,
    pd,
    root_mean_squared_error,
    y_train_log2,
    y_val,
):
    oof_bad = pd.Series(0.0, index=X_train2.index)
    fold_rmse_bad = []
    for tr_bad, va_bad in kf.split(X_train2):
        bad_model = CatBoostRegressor(
            learning_rate=0.05, iterations=4000, depth=5,
            cat_features=categorical, verbose=False, random_seed=42,
        )
        bad_model.fit(
            X_train2.iloc[tr_bad], y_train_log2.iloc[tr_bad],
            eval_set=(X_val, np.log1p(y_val)),
            early_stopping_rounds=150
        )
        pred_bad = bad_model.predict(X_train2.iloc[va_bad])
        oof_bad.iloc[va_bad] = pred_bad
        fold_rmse_bad.append(root_mean_squared_error(y_train_log2.iloc[va_bad], pred_bad))
    return fold_rmse_bad, oof_bad


@app.cell
def _(fold_rmse_bad, np, oof_bad, root_mean_squared_error, y_train_log2):
    print(fold_rmse_bad)
    print(f"Mean: {np.mean(fold_rmse_bad)} +- {np.std(fold_rmse_bad)}")
    print(root_mean_squared_error(y_train_log2, oof_bad))


@app.cell
def _(
    X_train_mask,
    oof_bad,
    oof_cat,
    root_mean_squared_error,
    y_train_log_mask,
):
    common = X_train_mask.index

    print(f"cat: {root_mean_squared_error(y_train_log_mask, oof_cat)}")
    print(f"bad: {root_mean_squared_error(y_train_log_mask, oof_bad.loc[common])}")
    return (common,)


@app.cell
def _(X_train2, common, np, oof_bad, pd, y_train_log2):
    extra = X_train2.index.difference(common)
    pd.DataFrame({
        "real": np.expm1(y_train_log2.loc[extra]),
        "pred": np.expm1(oof_bad.loc[extra]),
    })


@app.cell
def _(
    CatBoostRegressor,
    X_test,
    X_train_mask,
    X_val_mask,
    categorical,
    np,
    root_mean_squared_error,
    y_test,
    y_train_log_mask,
    y_val_mask,
):
    cat_test = CatBoostRegressor(
        learning_rate=0.05, iterations=4000, depth=5,
        cat_features=categorical, verbose=False, random_seed=42,
    )
    cat_test.fit(
        X_train_mask, y_train_log_mask,
        eval_set=(X_val_mask, np.log1p(y_val_mask)),
        early_stopping_rounds=150,
    )

    pred_test = cat_test.predict(X_test)
    print(root_mean_squared_error(np.log1p(y_test), pred_test))
    return (pred_test,)


@app.cell
def _(X, categorical, pd):
    test_raw = pd.read_csv("data/test.csv")
    test = test_raw[X.columns].copy()
    test[categorical] = test[categorical].fillna("None")
    return test, test_raw


@app.cell
def _(categorical, train, y):
    train_f = train.drop(columns=["Id", "SalePrice"])
    train_f[categorical] = train_f[categorical].fillna("None")
    y_f = y[train_f["GrLivArea"] < 4000]
    train_f = train_f[train_f["GrLivArea"] < 4000]
    return train_f, y_f


@app.cell
def _(CatBoostRegressor, categorical, np, train_f, y_f):
    n_iter = int((1292+1025+1410+1127+1063)/5)
    cat_final = CatBoostRegressor(
        learning_rate=0.05, iterations=n_iter, depth=5,
        cat_features=categorical, verbose=False, random_seed=42,
    )
    cat_final.fit(train_f, np.log1p(y_f))
    return (cat_final,)


@app.cell
def _(cat_final, test):
    pred_final = cat_final.predict(test)
    return (pred_final,)


@app.cell
def _(np, pd, pred_final, test_raw):
    pred_price = np.expm1(pred_final)

    submission = pd.DataFrame({
        "Id": test_raw["Id"],
        "SalePrice": pred_price
    })

    submission.to_csv("submission.csv", index=False)


@app.cell
def _(X_test, np, pd, pred_test, y_test):
    err_test = pd.Series(np.log1p(y_test) - pred_test, index=X_test.index)
    err_test.abs().sort_values(ascending=False).head(5)


if __name__ == "__main__":
    app.run()
