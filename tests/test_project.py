import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.download_data import ROOT, download
from src.predict import predict, read_input
from src.preprocessing import FEATURES, LABELS, folds, prepare, read_raw, split, suspect_brightness
from src.train import MODEL, RESULTS

EXAMPLES = ROOT / "examples"


def test_archive_and_schema():
    assert download().is_file()
    data = read_raw()
    x, y = prepare(data)
    assert x.shape == (1941, 27) and set(y) == set(LABELS)
    assert list(x) == FEATURES and set(x).isdisjoint(LABELS)
    assert not x.duplicated().any()
    assert x.index[suspect_brightness(x)].tolist() == [519, 592]


@pytest.mark.parametrize("values", [[0, 0], [1, 1], [.5, .5], [np.nan, 0]])
def test_bad_target(values):
    data = read_raw().astype(float)
    data.loc[1, LABELS[:2]] = values
    with pytest.raises(ValueError, match="метка"):
        prepare(data)


def test_group_separation():
    x, y = prepare(read_raw())
    tr, te, yt, ye, g = split(x, y)
    assert (len(tr), len(te)) == (1552, 389)
    assert set(yt) == set(ye) == set(LABELS)
    assert g[530] == g[679] and g[1776] == g[1777]
    assert set(g[tr.index]).isdisjoint(g[te.index])
    assert tr.merge(te, on=FEATURES).empty
    seen = []
    for a, b in folds(tr, yt, g[tr.index]):
        assert set(g[tr.index[a]]).isdisjoint(g[tr.index[b]])
        assert set(yt.iloc[b]) == set(LABELS)
        seen.extend(b)
    assert sorted(seen) == list(range(len(tr)))


@pytest.mark.parametrize("name,reason", [
    ("missing", "Нет столбцов"), ("text", "не число"), ("empty_cell", "пропуск"),
    ("negative", "неотрицательное"), ("absent", "не найден")])
def test_bad_file(name, reason):
    with pytest.raises(ValueError, match=reason):
        predict(EXAMPLES / f"{name}.csv")


@pytest.mark.parametrize("col,value", [
    ("X_Maximum", 1), ("Pixels_Areas", 0), ("Y_Perimeter", 1.5),
    ("TypeOfSteel_A400", 1), ("Edges_Index", 2), ("Minimum_of_Luminosity", 150),
    ("LogOfAreas", "inf"), ("Pastry", 1)])
def test_bad_value(tmp_path, col, value):
    path = tmp_path / "input.csv"
    pd.read_csv(EXAMPLES / "valid.csv").assign(**{col: value}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_input(path)


@pytest.mark.parametrize("text", ["", "a,a\n1,2", "a,b\n1", "a,b\n1,2,3"])
def test_malformed_csv(tmp_path, text):
    path = tmp_path / "input.csv"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_input(path)


def test_order_batch_and_proba(tmp_path):
    single = read_input(EXAMPLES / "valid.csv")
    batch = tmp_path / "batch.csv"
    pd.concat([single, single])[FEATURES[::-1]].to_csv(batch, index=False)
    out = predict(batch)
    assert out.prediction.tolist() == ["Pastry", "Pastry"]
    assert np.allclose(out[LABELS].sum(axis=1), 1)
    assert np.allclose(out.Pastry, .6)


def test_saved_experiment():
    x, y = prepare(read_raw())
    _, test, _, truth, _ = split(x, y)
    pd.testing.assert_frame_equal(test.iloc[:1].reset_index(drop=True), read_input(EXAMPLES / "valid.csv"))
    model = joblib.load(MODEL)["model"]
    actual = model.predict(test)
    saved = pd.read_csv(RESULTS / "predictions.csv", index_col=0)
    assert saved.index.equals(test.index)
    assert np.array_equal(actual, saved.Forest)
    assert np.array_equal(truth, saved.actual)
    metrics = pd.read_csv(RESULTS / "metrics.csv", index_col=0)
    assert np.isclose(metrics.loc["Forest", "f1_macro"], f1_score(truth, actual, average="macro"))
