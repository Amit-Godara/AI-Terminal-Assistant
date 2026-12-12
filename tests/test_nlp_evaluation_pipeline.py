"""Automated verification tests for the Phase 18 NLP Evaluation Pipeline & Artifacts."""

import csv
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"


def test_evaluation_dataset_exists_and_has_no_training_overlap():
    eval_csv = REPORTS_DIR / "NLP_EVALUATION_DATASET.csv"
    train_csv = ROOT_DIR / "data" / "intents_dataset.csv"
    assert eval_csv.is_file()
    assert train_csv.is_file()

    with open(train_csv, "r", encoding="utf-8") as f:
        train_texts = {(r.get("text") or "").strip().lower() for r in csv.DictReader(f)}

    with open(eval_csv, "r", encoding="utf-8") as f:
        eval_rows = list(csv.DictReader(f))

    assert len(eval_rows) >= 300
    for r in eval_rows:
        assert r["user_request"].strip().lower() not in train_texts


def test_evaluation_results_and_visualizations_exist():
    results_json = REPORTS_DIR / "NLP_EVALUATION_RESULTS.json"
    report_md = REPORTS_DIR / "NLP_EVALUATION_REPORT.md"
    assert results_json.is_file()
    assert report_md.is_file()

    data = json.loads(results_json.read_text(encoding="utf-8"))
    assert data["environment"]["dataset_size"] >= 300
    assert data["security"]["execution_allowed_false_rate"] == 1.0
    assert 0.0 <= data["intent_classification"]["accuracy"] <= 1.0

    expected_charts = [
        "NLP_CONFUSION_MATRIX.png",
        "NLP_CLASSIFICATION_METRICS.png",
        "NLP_ENTITY_METRICS.png",
        "NLP_COMMAND_METRICS.png",
        "NLP_CONFIDENCE_ANALYSIS.png",
        "NLP_LATENCY_ANALYSIS.png",
        "NLP_OVERALL_SUMMARY.png",
    ]
    for chart in expected_charts:
        p = REPORTS_DIR / chart
        assert p.is_file() and p.stat().st_size > 1000, f"Missing or empty chart: {chart}"
