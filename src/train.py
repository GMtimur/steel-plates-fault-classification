"""Запуск из корня проекта командой python -m src.train."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from src.download_data import ROOT
from src.preprocessing import FEATURES, LABELS, SEED, folds, prepare, read_raw, split

RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "random_forest.joblib"


def fit_models(x, y, groups):
    splits = list(folds(x, y, groups))
    candidates = {
        "Dummy": (DummyClassifier(strategy="most_frequent"), {}),
        "Tree": (DecisionTreeClassifier(random_state=SEED),
                 {"max_depth": [5, 10, None], "min_samples_leaf": [1, 4]}),
        "Forest": (RandomForestClassifier(n_estimators=150, random_state=SEED),
                   {"max_depth": [12, None], "min_samples_leaf": [1, 3],
                    "class_weight": [None, "balanced"]}),
    }
    models, rows = {}, []
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(model, grid, cv=splits, scoring="f1_macro", error_score="raise")
        search.fit(x, y)
        models[name] = search.best_estimator_
        scores = search.cv_results_
        for i, params in enumerate(scores["params"]):
            rows.append(dict(model=name, params=json.dumps(params, sort_keys=True),
                             best=i == search.best_index_, mean=scores["mean_test_score"][i],
                             std=scores["std_test_score"][i],
                             **{f"fold_{k+1}": scores[f"split{k}_test_score"][i]
                                for k in range(len(splits))}))
    return models, pd.DataFrame(rows)


def evaluate(models, cv, x, y):
    metrics, reports = [], []
    predictions = y.to_frame("actual")
    for name, model in models.items():
        pred = model.predict(x)
        predictions[name] = pred
        report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
        macro = report["macro avg"]
        best = cv.loc[(cv.model == name) & cv.best].iloc[0]
        metrics.append(dict(model=name, accuracy=accuracy_score(y, pred),
                            precision_macro=macro["precision"], recall_macro=macro["recall"],
                            f1_macro=macro["f1-score"], f1_weighted=report["weighted avg"]["f1-score"],
                            cv_mean=best["mean"], cv_std=best["std"]))
        reports.extend(dict(model=name, fault=c, **report[c]) for c in LABELS)
        matrix = confusion_matrix(y, pred, labels=LABELS)
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
            RESULTS / f"confusion_{name}.csv", index_label="actual")
    forest = models["Forest"]
    predictions["confidence"] = forest.predict_proba(x).max(axis=1)
    predictions.to_csv(RESULTS / "predictions.csv")
    pd.DataFrame(reports).to_csv(RESULTS / "classification_report.csv", index=False)
    metrics = pd.DataFrame(metrics).set_index("model")
    metrics.to_csv(RESULTS / "metrics.csv")
    importance = pd.Series(forest.feature_importances_, index=FEATURES, name="importance")
    importance.sort_values(ascending=False).to_csv(RESULTS / "importance.csv", index_label="feature")
    return metrics, predictions


def save_examples(test):
    path = ROOT / "examples"
    path.mkdir(exist_ok=True)
    example = test.iloc[:1]
    example.to_csv(path / "valid.csv", index=False)
    example.drop(columns="Pixels_Areas").to_csv(path / "missing.csv", index=False)
    example.assign(Pixels_Areas=-1).to_csv(path / "negative.csv", index=False)
    example.assign(X_Minimum="abc").to_csv(path / "text.csv", index=False)
    example.assign(X_Minimum=np.nan).to_csv(path / "empty_cell.csv", index=False)


def experiment(x, y):
    RESULTS.mkdir(exist_ok=True)
    train, test, y_train, y_test, groups = split(x, y)
    partition = pd.DataFrame({"group": groups, "part": "train", "cv_fold": 0})
    partition.loc[test.index, "part"] = "test"
    train_groups = groups.loc[train.index]
    for k, (_, val) in enumerate(folds(train, y_train, train_groups), 1):
        partition.loc[train.index[val], "cv_fold"] = k
    partition.to_csv(RESULTS / "split.csv")
    models, cv = fit_models(train, y_train, train_groups)
    cv.to_csv(RESULTS / "cv.csv", index=False)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": models["Forest"], "features": FEATURES, "classes": LABELS,
                 "sklearn": sklearn.__version__, "seed": SEED}, MODEL, compress=3)
    save_examples(test)
    return evaluate(models, cv, test, y_test)


def main():
    from src.plots import explore, plot_results
    data = read_raw()
    x, y = prepare(data)
    metrics, predictions = experiment(x, y)
    train, _, y_train, _, _ = split(x, y)
    explore(train, y_train, y)
    plot_results(metrics)
    print(metrics.round(4).to_string())
    print(predictions.head())


if __name__ == "__main__":
    main()
