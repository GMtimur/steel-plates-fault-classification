"""Графики для отчёта и ноутбука."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import LABELS
from src.train import RESULTS

BLUE, TEAL, ORANGE = "#225373", "#007D79", "#C85C26"
FIG = RESULTS / "figures"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / f"{name}.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def explore(train, y_train, y):
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    FIG.mkdir(parents=True, exist_ok=True)
    train.describe().T.to_csv(RESULTS / "train_stats.csv")
    corr = train.corr(method="spearman")
    corr.to_csv(RESULTS / "spearman.csv")
    counts = y.value_counts().sort_values()
    counts.to_csv(RESULTS / "classes.csv")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(counts.index, counts, color=BLUE)
    ax.bar_label(bars, padding=5, labels=[f"{n}  ({n/len(y):.1%})" for n in counts])
    ax.set(xlim=(0, counts.max()*1.28), ylabel="Класс", xlabel="Число наблюдений",
           title=f"Типы дефектов во всём наборе UCI (n = {len(y)})")
    ax.grid(axis="y", visible=False)
    save(fig, "classes")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7))
    for ax, col in zip(axes.flat, ["LogOfAreas", "Orientation_Index", "Luminosity_Index",
                                  "Steel_Plate_Thickness"]):
        ax.hist(train[col], bins=30, color=TEAL)
        ax.set(xlabel=col, ylabel="Число наблюдений")
    fig.suptitle("Распределения признаков в обучающей выборке")
    save(fig, "distributions")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=train.assign(fault=y_train), x="LogOfAreas", y="fault",
                order=LABELS, color="#93CECF", fliersize=3, ax=ax)
    ax.set(title="Логарифм площади по типам дефектов в обучающей выборке",
           xlabel="LogOfAreas", ylabel="Тип дефекта")
    save(fig, "areas")

    cols = ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "LogOfAreas", "SigmoidOfAreas",
            "Square_Index", "Orientation_Index", "Luminosity_Index"]
    fig, ax = plt.subplots(figsize=(10.5, 8))
    sns.heatmap(corr.loc[cols, cols], annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                cbar_kws={"label": "Коэффициент Спирмена"}, ax=ax)
    ax.tick_params(axis="x", rotation=55)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.set(title="Связи между признаками на обучающих данных", xlabel="Признак", ylabel="Признак")
    save(fig, "correlation")


def plot_results(metrics):
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (key, title, color) in enumerate([("accuracy", "Accuracy", BLUE),
                                           ("f1_macro", "F1 macro", TEAL),
                                           ("f1_weighted", "F1 weighted", ORANGE)]):
        bars = ax.bar(np.arange(3) + (i-1)*.25, metrics[key], width=.24, label=title, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(range(3), ["Частый класс", "Дерево", "Случайный лес"])
    ax.set(ylim=(0, 1.06), title="Сравнение моделей на отложенных данных",
           xlabel="Модель", ylabel="Значение метрики")
    ax.legend(ncol=3, loc="upper left")
    save(fig, "models")

    matrix = pd.read_csv(RESULTS / "confusion_Forest.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", linewidths=.5,
                cbar_kws={"label": "Число наблюдений"}, ax=ax)
    ax.set(title="Ошибки случайного леса на тесте", xlabel="Прогноз", ylabel="Истинный класс")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    save(fig, "confusion")

    values = pd.read_csv(RESULTS / "importance.csv", index_col=0).importance.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.3))
    bars = ax.barh(values.index, values, color=TEAL)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set(title="Десять наиболее важных признаков случайного леса",
           xlabel="Доля суммарного снижения неоднородности", ylabel="Признак",
           xlim=(0, values.max()*1.17))
    ax.grid(axis="y", visible=False)
    save(fig, "importance")
