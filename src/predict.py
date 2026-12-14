"""Прогноз для CSV с одной или несколькими строками измерений."""
import argparse
import csv
from pathlib import Path
import sys

import joblib
import pandas as pd
import sklearn

from src.preprocessing import FEATURES, LABELS, suspect_brightness, validate
from src.train import MODEL


def read_input(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Файл не найден: {path}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError("CSV пуст")
        if len(set(header)) != len(header):
            raise ValueError("Повторяющиеся заголовки")
        rows = []
        for number, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Строка {number}: неверное число полей")
            rows.append(row)
    return validate(pd.DataFrame(rows, columns=header))


def predict(path, model_path=MODEL):
    x = read_input(path)
    if suspect_brightness(x).any():
        print("Предупреждение: проверьте сумму яркости и площадь.", file=sys.stderr)
    if not Path(model_path).is_file():
        raise ValueError("Нет модели. Выполните python -m src.train")
    bundle = joblib.load(model_path)
    if (bundle["features"] != FEATURES or bundle["classes"] != LABELS
            or bundle["sklearn"] != sklearn.__version__):
        raise ValueError("Версия или схема не совпадает. Повторите обучение.")
    model = bundle["model"]
    result = pd.DataFrame(model.predict_proba(x), columns=model.classes_)[LABELS]
    result.insert(0, "prediction", model.predict(x))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        result = predict(args.csv)
        if args.output:
            result.to_csv(args.output, index=False, mode="x")
        print(result.round(4).to_string(index=False))
    except (ValueError, OSError, csv.Error, EOFError, KeyError) as error:
        parser.exit(2, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
