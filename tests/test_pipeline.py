"""Reproducibility tests for the churn pipeline.

The notebooks/ scripts read and write ../data/, so each test copies what it
needs into a temporary folder with the same layout and runs the real scripts.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "telco_churn_clean.csv"


def run_step(workdir, script):
    subprocess.run([sys.executable, script], cwd=workdir / "notebooks", check=True, capture_output=True)


def make_workdir(tmp_path, scripts):
    (tmp_path / "data").mkdir()
    (tmp_path / "notebooks").mkdir()
    for s in scripts:
        shutil.copy(ROOT / "notebooks" / s, tmp_path / "notebooks" / s)
    return tmp_path


def test_clean_data_follows_the_step1_recipe():
    df = pd.read_csv(CLEAN)
    assert len(df) == 7043
    assert set(df["Churn"].unique()) == {0, 1}
    assert np.allclose(df["clv_proxy"], df["tenure"] * df["MonthlyCharges"])
    assert (df["has_internet"] == (df["InternetService"] != "No").astype(int)).all()
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    assert (df["num_addon_services"] == (df[addons] == "Yes").sum(axis=1)).all()
    assert df["TotalCharges"].notna().all()


def test_scoring_rules_on_three_customers(tmp_path):
    wd = make_workdir(tmp_path, ["03_business_scoring.py"])
    pd.DataFrame({
        "churn_prob": [0.9, 0.5, 0.1],
        "clv_proxy": [1000.0, 100.0, 5000.0],
    }).to_csv(wd / "data" / "test_predictions.csv", index=False)
    run_step(wd, "03_business_scoring.py")
    out = pd.read_csv(wd / "data" / "scored_customers.csv")
    assert list(out["risk_tier"]) == ["High", "Medium", "Low"]
    assert out["expected_value_saved"].tolist() == pytest.approx([270.0, 15.0, 150.0])
    assert out["expected_roi"].tolist() == pytest.approx([220.0, -35.0, 100.0])
    assert out["priority_score"].tolist() == pytest.approx([900.0, 50.0, 500.0])


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    wd = make_workdir(tmp_path_factory.mktemp("run"), ["02_model_calibration.py", "03_business_scoring.py"])
    shutil.copy(CLEAN, wd / "data" / CLEAN.name)
    run_step(wd, "02_model_calibration.py")
    run_step(wd, "03_business_scoring.py")
    return pd.read_csv(wd / "data" / "scored_customers.csv")


def test_model_reproduces_published_auc(full_run):
    assert len(full_run) == 1409
    assert roc_auc_score(full_run["Churn"], full_run["churn_prob"]) == pytest.approx(0.845, abs=0.01)


def test_targeting_reproduces_published_gains(full_run):
    worth = full_run[full_run["expected_roi"] > 0]
    net = worth["expected_value_saved"].sum() - 50 * len(worth)
    rule = full_run[full_run["churn_prob"] >= 0.5]
    rule_net = rule["expected_value_saved"].sum() - 50 * len(rule)
    assert net == pytest.approx(122_995, rel=0.01)
    assert rule_net == pytest.approx(27_164, rel=0.02)
    assert net > rule_net
