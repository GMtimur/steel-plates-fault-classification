"""Чтение UCI, проверка измерений и разделение близких наблюдений."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.download_data import download

SEED = 42
LABELS = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
FEATURES = """
X_Minimum X_Maximum Y_Minimum Y_Maximum Pixels_Areas X_Perimeter Y_Perimeter
Sum_of_Luminosity Minimum_of_Luminosity Maximum_of_Luminosity Length_of_Conveyer
TypeOfSteel_A300 TypeOfSteel_A400 Steel_Plate_Thickness Edges_Index Empty_Index
Square_Index Outside_X_Index Edges_X_Index Edges_Y_Index Outside_Global_Index
LogOfAreas Log_X_Index Log_Y_Index Orientation_Index Luminosity_Index SigmoidOfAreas
""".split()


def read_raw():
    with ZipFile(download()) as archive:
        names = archive.read("Faults27x7_var").decode().splitlines()
        with archive.open("Faults.NNA") as file:
            data = pd.read_csv(file, sep="\t", header=None)
    if names != FEATURES + LABELS or data.shape != (1941, 34):
        raise ValueError("Неожиданная структура UCI")
    data.columns = names
    data.index = pd.RangeIndex(1, len(data) + 1, name="row_id")
    return data


def validate(frame):
    missing = [c for c in FEATURES if c not in frame]
    if missing:
        raise ValueError("Нет столбцов: " + ", ".join(missing))
    if len(frame.columns) != len(FEATURES):
        raise ValueError("Лишние или повторяющиеся столбцы. Оставьте 27 признаков.")
    if frame.empty:
        raise ValueError("Нет строк данных")
    x = frame[FEATURES].copy()
    for i, name in enumerate(FEATURES):
        col = pd.to_numeric(x[name], errors="coerce")
        if pd.api.types.is_bool_dtype(col) or not np.isfinite(col).all():
            raise ValueError(f"{name}: пропуск, бесконечность или не число")
        if (col.abs() > np.finfo(np.float32).max).any():
            raise ValueError(f"{name}: слишком большое число")
        if i < 14 and ((col < 0) | (col % 1 != 0)).any():
            raise ValueError(f"{name}: нужно неотрицательное целое число")
        x[name] = col.astype(float)
    if not (x.TypeOfSteel_A300 + x.TypeOfSteel_A400 == 1).all():
        raise ValueError("Укажите один тип стали A300 или A400")
    positive = ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "Steel_Plate_Thickness",
                "Length_of_Conveyer"]
    for name in positive:
        if (x[name] <= 0).any():
            raise ValueError(f"{name}: значение должно быть положительным")
    if (x.X_Minimum >= x.X_Maximum).any() or (x.Y_Minimum >= x.Y_Maximum).any():
        raise ValueError("Проверьте границы X и Y")
    if (x.Minimum_of_Luminosity > x.Maximum_of_Luminosity).any():
        raise ValueError("Минимум яркости превышает максимум")
    for name in FEATURES[14:21] + ["SigmoidOfAreas", "Orientation_Index", "Luminosity_Index"]:
        low = -1 if name in ("Orientation_Index", "Luminosity_Index") else 0
        if not x[name].between(low, 1).all():
            raise ValueError(f"{name}: ожидается индекс от {low} до 1")
    return x


def prepare(data):
    labels = data[LABELS]
    if not labels.isin([0, 1]).all().all() or not labels.sum(axis=1).eq(1).all():
        raise ValueError("Нужна ровно одна активная бинарная метка на строку")
    return validate(data[FEATURES]), labels.idxmax(axis=1).rename("fault")


def suspect_brightness(x):
    mean = x.Sum_of_Luminosity / x.Pixels_Areas
    return ~mean.between(x.Minimum_of_Luminosity, x.Maximum_of_Luminosity)


def observation_groups(x):
    """Объединяем пересекающиеся прямоугольники для одной марки и толщины."""
    groups = pd.Series(x.index, index=x.index, name="group")
    for _, part in x.groupby(["TypeOfSteel_A300", "Steel_Plate_Thickness"]):
        active = []
        for row in part.sort_values("Y_Minimum").itertuples():
            active = [r for r in active if r.Y_Maximum > row.Y_Minimum]
            for r in active:
                if r.X_Minimum < row.X_Maximum and row.X_Minimum < r.X_Maximum:
                    groups.loc[groups == groups[row.Index]] = groups[r.Index]
            active.append(row)
    return groups


def folds(x, y, groups):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, test in cv.split(x, y, groups):
        if set(groups.iloc[train]) & set(groups.iloc[test]):
            raise ValueError("Общая группа в двух частях")
        yield train, test


def split(x, y):
    groups = observation_groups(x)
    train, test = next(folds(x, y, groups))
    return x.iloc[train], x.iloc[test], y.iloc[train], y.iloc[test], groups
