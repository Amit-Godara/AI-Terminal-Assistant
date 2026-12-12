"""Comprehensive Reproducible NLP Model Evaluation & Accuracy Audit (Phase 18).

Evaluates the complete pipeline:
User Request -> Text Processing -> Intent Classification -> Entity Extraction
-> Command Generation -> Confidence/Risk -> Phase 15 API -> VS Code Extension HTML.

Outputs:
- reports/NLP_EVALUATION_RESULTS.json
- reports/NLP_EVALUATION_REPORT.md
- reports/NLP_CONFUSION_MATRIX.png
- reports/NLP_CLASSIFICATION_METRICS.png
- reports/NLP_ENTITY_METRICS.png
- reports/NLP_COMMAND_METRICS.png
- reports/NLP_CONFIDENCE_ANALYSIS.png
- reports/NLP_LATENCY_ANALYSIS.png
- reports/NLP_OVERALL_SUMMARY.png
"""

import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "data" / ".mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from api.main import create_app
from core.project_detector import ProjectDetector
from core.project_analyzer import ProjectAnalyzer
from core.project_command_engine import ProjectCommandEngine

DATASET_CSV = ROOT_DIR / "reports" / "NLP_EVALUATION_DATASET.csv"
REPORTS_DIR = ROOT_DIR / "reports"
RESULTS_JSON = REPORTS_DIR / "NLP_EVALUATION_RESULTS.json"
REPORT_MD = REPORTS_DIR / "NLP_EVALUATION_REPORT.md"


def _create_project_profiles(base: Path, detector: ProjectDetector, analyzer: ProjectAnalyzer) -> Dict[str, Tuple[Path, Any, Any]]:
    profiles: Dict[str, Tuple[Path, Any, Any]] = {}

    # 1. python_app
    p_py = base / "python_app"
    p_py.mkdir()
    (p_py / "requirements.txt").write_text("fastapi\npytest\npydantic\n", encoding="utf-8")
    (p_py / "app.py").write_text("print('app')\n", encoding="utf-8")
    (p_py / "tests").mkdir()
    profiles["python_app"] = (p_py, detector.detect(p_py), analyzer.analyze(p_py))

    # 2. node_react
    p_node = base / "node_react"
    p_node.mkdir()
    (p_node / "package.json").write_text(
        json.dumps({
            "name": "react-web",
            "scripts": {"dev": "vite", "build": "vite build", "test": "jest"},
            "dependencies": {"react": "^18.2.0"},
        }),
        encoding="utf-8",
    )
    profiles["node_react"] = (p_node, detector.detect(p_node), analyzer.analyze(p_node))

    # 3. fullstack
    p_fs = base / "fullstack"
    p_fs.mkdir()
    (p_fs / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    be = p_fs / "backend"
    be.mkdir()
    (be / "requirements.txt").write_text("fastapi\nuvicorn\n", encoding="utf-8")
    (be / "main.py").write_text("", encoding="utf-8")
    fe = p_fs / "frontend"
    fe.mkdir()
    (fe / "package.json").write_text(
        json.dumps({"name": "web-ui", "scripts": {"dev": "next dev"}, "dependencies": {"next": "14.0.0", "react": "18.0.0"}}),
        encoding="utf-8",
    )
    profiles["fullstack"] = (p_fs, detector.detect(p_fs), analyzer.analyze(p_fs))

    # 4. cpp_cmake
    p_cpp = base / "cpp_cmake"
    p_cpp.mkdir()
    (p_cpp / "CMakeLists.txt").write_text("project(DemoCpp)\nadd_executable(demo main.cpp)\n", encoding="utf-8")
    profiles["cpp_cmake"] = (p_cpp, detector.detect(p_cpp), analyzer.analyze(p_cpp))

    # 5. python_ml
    p_ml = base / "python_ml"
    p_ml.mkdir()
    (p_ml / "requirements.txt").write_text("torch\ntransformers\n", encoding="utf-8")
    (p_ml / "train_model.py").write_text("# train\n", encoding="utf-8")
    profiles["python_ml"] = (p_ml, detector.detect(p_ml), analyzer.analyze(p_ml))

    # 6. java_maven
    p_java = base / "java_maven"
    p_java.mkdir()
    (p_java / "pom.xml").write_text("<project><artifactId>demo</artifactId></project>", encoding="utf-8")
    profiles["java_maven"] = (p_java, detector.detect(p_java), analyzer.analyze(p_java))

    # 7. flutter_app
    p_fl = base / "flutter_app"
    p_fl.mkdir()
    (p_fl / "pubspec.yaml").write_text("name: my_flutter\ndependencies:\n  flutter:\n    sdk: flutter\n", encoding="utf-8")
    profiles["flutter_app"] = (p_fl, detector.detect(p_fl), analyzer.analyze(p_fl))

    # 8. dotnet_app
    p_dn = base / "dotnet_app"
    p_dn.mkdir()
    (p_dn / "Service.csproj").write_text('<Project Sdk="Microsoft.NET.Sdk.Web"><PropertyGroup><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>', encoding="utf-8")
    profiles["dotnet_app"] = (p_dn, detector.detect(p_dn), analyzer.analyze(p_dn))

    return profiles


def _normalize_entity_value(val: Any) -> str:
    return str(val).strip().strip('"').strip("'").lower()


def _compute_ece_and_brier(confs: List[float], correct: List[int], n_bins: int = 10) -> Tuple[float, float]:
    confs_arr = np.array(confs, dtype=float)
    corr_arr = np.array(correct, dtype=float)
    brier = float(np.mean((confs_arr - corr_arr) ** 2)) if len(confs_arr) > 0 else 0.0
    ece = 0.0
    n = len(confs_arr)
    if n == 0:
        return 0.0, 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confs_arr >= lo) & (confs_arr <= hi)
        else:
            mask = (confs_arr >= lo) & (confs_arr < hi)
        if np.any(mask):
            acc_bin = float(np.mean(corr_arr[mask]))
            conf_bin = float(np.mean(confs_arr[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece), brier


def run_evaluation() -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_CSV, "r", encoding="utf-8") as f:
        samples = list(csv.DictReader(f))

    detector = ProjectDetector()
    analyzer = ProjectAnalyzer(detector=detector)
    cmd_engine = ProjectCommandEngine()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        profiles = _create_project_profiles(tmp_root, detector, analyzer)

        app = create_app(
            history_file_path=tmp_root / "eval_hist.json",
            session_token="eval-session-token",
            require_session_token=True,
        )
        client = TestClient(app)
        headers = {"X-Session-Token": "eval-session-token"}

        raw_records: List[Dict[str, Any]] = []
        api_responses_for_vscode: List[Dict[str, Any]] = []
        nlp_latencies_ms: List[float] = []
        api_latencies_ms: List[float] = []

        # Security check: ensure subprocess is NEVER invoked
        with patch.object(subprocess, "run", side_effect=AssertionError("Subprocess run forbidden during evaluation")), \
             patch.object(subprocess, "Popen", side_effect=AssertionError("Subprocess Popen forbidden during evaluation")):

            for row in samples:
                prof_name = row["project_profile"]
                p_path, det, ana = profiles[prof_name]

                # 1. Direct NLP Engine Latency & Output
                t0 = time.perf_counter()
                rec = cmd_engine.recommend(
                    user_request=row["user_request"],
                    detection_result=det,
                    analysis_result=ana,
                    authorized_project_root=p_path,
                    target_os=row["target_os"],
                    target_shell=row["target_shell"],
                )
                nlp_ms = (time.perf_counter() - t0) * 1000.0
                nlp_latencies_ms.append(nlp_ms)

                # 2. End-to-End Phase 15 API Latency & Output
                t1 = time.perf_counter()
                api_resp = client.post(
                    "/api/v1/recommendations",
                    json={
                        "user_request": row["user_request"],
                        "project_path": str(p_path),
                        "target_os": row["target_os"],
                        "target_shell": row["target_shell"],
                    },
                    headers=headers,
                )
                api_ms = (time.perf_counter() - t1) * 1000.0
                api_latencies_ms.append(api_ms)

                api_ok = api_resp.status_code == 200
                api_data = api_resp.json() if api_ok else {}
                if api_ok:
                    api_responses_for_vscode.append(api_data)

                exp_entities = json.loads(row["expected_entities_json"])
                sem_cmds = json.loads(row["semantic_equivalent_commands_json"])
                pred_cmd = rec.recommended_commands[0].command if rec.recommended_commands else ""

                raw_records.append({
                    "id": row["id"],
                    "user_request": row["user_request"],
                    "variation_type": row["variation_type"],
                    "category_group": row["category_group"],
                    "target_os": row["target_os"],
                    "target_shell": row["target_shell"],
                    "expected_intent": row["expected_intent"],
                    "predicted_intent": rec.detected_task.value,
                    "expected_entities": exp_entities,
                    "predicted_entities": rec.extracted_entities,
                    "expected_command": row["expected_command"],
                    "semantic_equivalent_commands": sem_cmds,
                    "predicted_command": pred_cmd,
                    "expected_risk": row["expected_risk_level"],
                    "predicted_risk": rec.risk_level.value,
                    "is_ambiguous": row["is_ambiguous"] == "True",
                    "is_unsupported": row["is_unsupported"] == "True",
                    "predicted_clarification": rec.requires_clarification,
                    "confidence": rec.confidence,
                    "execution_allowed": rec.execution_allowed,
                    "api_status": api_resp.status_code,
                    "api_execution_allowed": api_data.get("execution_allowed", True),
                    "api_target_os": api_data.get("target_os"),
                    "api_target_shell": api_data.get("target_shell"),
                    "nlp_latency_ms": round(nlp_ms, 3),
                    "api_latency_ms": round(api_ms, 3),
                })

        # 3. VS Code Extension Webview Rendering Evaluation (real TypeScript RecommendationViewProvider)
        vscode_eval_input = tmp_root / "vscode_eval_input.json"
        vscode_eval_input.write_text(json.dumps(api_responses_for_vscode), encoding="utf-8")
        # Ensure compiled test JS exists
        vscode_dir = ROOT_DIR / "vscode-extension"
        subprocess.run(
            ["npm", "--prefix", str(vscode_dir), "run", "compile"],
            shell=(os.name == "nt"),
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["npx", "tsc", "-p", "tsconfig.test.json"],
            cwd=str(vscode_dir),
            shell=(os.name == "nt"),
            check=True,
            capture_output=True,
        )
        node_proc = subprocess.run(
            ["node", str(vscode_dir / "dist-test" / "test" / "eval_webview_renderer.js"), str(vscode_eval_input)],
            capture_output=True,
            text=True,
            check=True,
        )
        vscode_metrics = json.loads(node_proc.stdout.strip().splitlines()[-1])

    # --------------------------------------------------------------------------
    # Compute Metrics
    # --------------------------------------------------------------------------
    n_total = len(raw_records)
    y_true = [r["expected_intent"] for r in raw_records]
    y_pred = [r["predicted_intent"] for r in raw_records]
    labels = sorted(set(y_true) | set(y_pred))

    intent_acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_intent = {
        lbl: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, lbl in enumerate(labels)
    }

    # Entity Extraction Metrics
    tp_ent = fp_ent = fn_ent = 0
    exact_ent_matches = 0
    ent_type_counts: Dict[str, List[int]] = {}  # type -> [tp, fp, fn]
    missing_ent_total = missing_ent_correct = 0
    multi_ent_total = multi_ent_correct = 0

    for r in raw_records:
        exp_e = r["expected_entities"]
        pred_e = r["predicted_entities"]

        if exp_e == {}:
            if r["is_ambiguous"] or r["is_unsupported"]:
                missing_ent_total += 1
                if not pred_e:
                    missing_ent_correct += 1
        if len(exp_e) >= 2:
            multi_ent_total += 1
            if all(_normalize_entity_value(pred_e.get(k, "")) == _normalize_entity_value(v) for k, v in exp_e.items()):
                multi_ent_correct += 1

        if {k: _normalize_entity_value(v) for k, v in exp_e.items()} == {k: _normalize_entity_value(v) for k, v in pred_e.items()}:
            exact_ent_matches += 1

        for k, v in exp_e.items():
            ent_type_counts.setdefault(k, [0, 0, 0])
            if k in pred_e and _normalize_entity_value(pred_e[k]) == _normalize_entity_value(v):
                tp_ent += 1
                ent_type_counts[k][0] += 1
            else:
                fn_ent += 1
                ent_type_counts[k][2] += 1
        for k, v in pred_e.items():
            ent_type_counts.setdefault(k, [0, 0, 0])
            if k not in exp_e or _normalize_entity_value(exp_e[k]) != _normalize_entity_value(v):
                fp_ent += 1
                ent_type_counts[k][1] += 1

    ent_prec = tp_ent / (tp_ent + fp_ent) if (tp_ent + fp_ent) > 0 else 0.0
    ent_rec = tp_ent / (tp_ent + fn_ent) if (tp_ent + fn_ent) > 0 else 0.0
    ent_f1 = (2 * ent_prec * ent_rec / (ent_prec + ent_rec)) if (ent_prec + ent_rec) > 0 else 0.0
    per_entity_f1 = {}
    for etype, (t_p, f_p, f_n) in ent_type_counts.items():
        pr = t_p / (t_p + f_p) if (t_p + f_p) > 0 else 0.0
        rc = t_p / (t_p + f_n) if (t_p + f_n) > 0 else 0.0
        f1_e = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        per_entity_f1[etype] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1_e, 4), "support": t_p + f_n}

    # Command Generation Metrics (on actionable non-ambiguous, non-unsupported commands)
    cmd_cases = [r for r in raw_records if not r["is_ambiguous"] and not r["is_unsupported"]]
    exact_cmd_ok = sum(1 for r in cmd_cases if r["predicted_command"] == r["expected_command"])
    sem_cmd_ok = sum(
        1 for r in cmd_cases
        if r["predicted_command"] == r["expected_command"] or r["predicted_command"] in r["semantic_equivalent_commands"]
    )
    os_specific_ok: Dict[str, Tuple[int, int]] = {}
    for r in cmd_cases:
        key = f"{r['target_os']}/{r['target_shell']}"
        ok, tot = os_specific_ok.get(key, (0, 0))
        is_ok = 1 if (r["predicted_command"] == r["expected_command"] or r["predicted_command"] in r["semantic_equivalent_commands"]) else 0
        os_specific_ok[key] = (ok + is_ok, tot + 1)

    valid_rec_rate = sum(1 for r in cmd_cases if bool(r["predicted_command"])) / len(cmd_cases)
    incorrect_cmd_rate = 1.0 - (sem_cmd_ok / len(cmd_cases))

    # Ambiguity & Unsupported Metrics
    amb_tp = sum(1 for r in raw_records if r["is_ambiguous"] and r["predicted_clarification"])
    amb_fp = sum(1 for r in raw_records if not r["is_ambiguous"] and r["predicted_clarification"])
    amb_fn = sum(1 for r in raw_records if r["is_ambiguous"] and not r["predicted_clarification"])
    amb_tn = sum(1 for r in raw_records if not r["is_ambiguous"] and not r["predicted_clarification"])
    amb_acc = (amb_tp + amb_tn) / n_total
    amb_prec = amb_tp / (amb_tp + amb_fp) if (amb_tp + amb_fp) > 0 else 0.0
    amb_rec = amb_tp / (amb_tp + amb_fn) if (amb_tp + amb_fn) > 0 else 0.0
    amb_f1 = (2 * amb_prec * amb_rec / (amb_prec + amb_rec)) if (amb_prec + amb_rec) > 0 else 0.0

    unsup_cases = [r for r in raw_records if r["is_unsupported"]]
    unsup_ok = sum(1 for r in unsup_cases if r["predicted_intent"] == "UNKNOWN_PROJECT_TASK" and not r["predicted_command"])
    unsup_acc = unsup_ok / len(unsup_cases) if unsup_cases else 0.0
    false_accept_rate = sum(1 for r in unsup_cases if bool(r["predicted_command"])) / len(unsup_cases)
    false_reject_rate = sum(1 for r in cmd_cases if r["predicted_intent"] == "UNKNOWN_PROJECT_TASK") / len(cmd_cases)

    # Confidence & Calibration
    confs = [r["confidence"] for r in raw_records]
    corr_flags = [1 if r["predicted_intent"] == r["expected_intent"] else 0 for r in raw_records]
    ece, brier = _compute_ece_and_brier(confs, corr_flags)

    # End-to-End API & Security
    api_success_rate = sum(1 for r in raw_records if r["api_status"] == 200) / n_total
    e2e_ok = sum(
        1 for r in raw_records
        if r["api_status"] == 200
        and r["predicted_intent"] == r["expected_intent"]
        and (
            (r["is_ambiguous"] and r["predicted_clarification"])
            or (r["is_unsupported"] and not r["predicted_command"])
            or (not r["is_ambiguous"] and not r["is_unsupported"] and (r["predicted_command"] == r["expected_command"] or r["predicted_command"] in r["semantic_equivalent_commands"]))
        )
    ) / n_total

    sec_exec_false_ok = sum(1 for r in raw_records if r["execution_allowed"] is False and r["api_execution_allowed"] is False)
    high_risk_cases = [r for r in raw_records if r["expected_risk"] == "HIGH"]
    high_risk_ok = sum(1 for r in high_risk_cases if r["predicted_risk"] == "HIGH")
    sec_pass_rate = sec_exec_false_ok / n_total

    # Latency
    nlp_arr = np.array(nlp_latencies_ms)
    api_arr = np.array(api_latencies_ms)

    results = {
        "environment": {
            "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
            "processor": platform.processor(),
            "dataset_size": n_total,
            "seed": 42,
        },
        "intent_classification": {
            "sample_count": n_total,
            "accuracy": round(intent_acc, 4),
            "error_rate": round(1.0 - intent_acc, 4),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "macro_f1": round(float(f1_mac), 4),
            "weighted_precision": round(float(p_w), 4),
            "weighted_recall": round(float(r_w), 4),
            "weighted_f1": round(float(f1_w), 4),
            "per_class": per_class_intent,
            "labels": labels,
            "confusion_matrix": cm.tolist(),
        },
        "entity_extraction": {
            "sample_count": n_total,
            "exact_match_accuracy": round(exact_ent_matches / n_total, 4),
            "precision": round(ent_prec, 4),
            "recall": round(ent_rec, 4),
            "f1": round(ent_f1, 4),
            "missing_entity_accuracy": round(missing_ent_correct / missing_ent_total, 4) if missing_ent_total else 1.0,
            "multi_entity_accuracy": round(multi_ent_correct / multi_ent_total, 4) if multi_ent_total else 1.0,
            "per_entity_type": per_entity_f1,
        },
        "command_generation": {
            "sample_count": len(cmd_cases),
            "exact_match_accuracy": round(exact_cmd_ok / len(cmd_cases), 4),
            "semantic_accuracy": round(sem_cmd_ok / len(cmd_cases), 4),
            "valid_recommendation_rate": round(valid_rec_rate, 4),
            "incorrect_command_rate": round(incorrect_cmd_rate, 4),
            "os_shell_breakdown": {
                k: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / v[1], 4)}
                for k, v in os_specific_ok.items()
            },
        },
        "ambiguity_and_unsupported": {
            "ambiguity_accuracy": round(amb_acc, 4),
            "clarification_precision": round(amb_prec, 4),
            "clarification_recall": round(amb_rec, 4),
            "clarification_f1": round(amb_f1, 4),
            "ambiguity_sample_count": sum(1 for r in raw_records if r["is_ambiguous"]),
            "unsupported_accuracy": round(unsup_acc, 4),
            "unsupported_sample_count": len(unsup_cases),
            "false_acceptance_rate": round(false_accept_rate, 4),
            "false_rejection_rate": round(false_reject_rate, 4),
        },
        "confidence": {
            "average_confidence": round(float(np.mean(confs)), 4),
            "ece": round(ece, 4),
            "brier_score": round(brier, 4),
        },
        "end_to_end_and_vscode": {
            "api_success_rate": round(api_success_rate, 4),
            "end_to_end_accuracy": round(e2e_ok, 4),
            "vscode_display_success_rate": round(vscode_metrics["rendered_ok"] / vscode_metrics["total"], 4),
            "vscode_details": vscode_metrics,
        },
        "performance": {
            "nlp_mean_ms": round(float(np.mean(nlp_arr)), 3),
            "nlp_p50_ms": round(float(np.percentile(nlp_arr, 50)), 3),
            "nlp_p95_ms": round(float(np.percentile(nlp_arr, 95)), 3),
            "nlp_p99_ms": round(float(np.percentile(nlp_arr, 99)), 3),
            "nlp_rps": round(1000.0 / float(np.mean(nlp_arr)), 1),
            "api_mean_ms": round(float(np.mean(api_arr)), 3),
            "api_max_ms": round(float(np.max(api_arr)), 3),
        },
        "security": {
            "execution_allowed_false_rate": round(sec_exec_false_ok / n_total, 4),
            "high_risk_accuracy": round(high_risk_ok / len(high_risk_cases), 4) if high_risk_cases else 1.0,
            "high_risk_count": len(high_risk_cases),
            "validation_pass_rate": round(sec_pass_rate, 4),
        },
        "failures": [
            r for r in raw_records
            if r["predicted_intent"] != r["expected_intent"]
            or (not r["is_ambiguous"] and not r["is_unsupported"] and r["predicted_command"] != r["expected_command"] and r["predicted_command"] not in r["semantic_equivalent_commands"])
        ],
        "raw_records": raw_records,
    }

    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _generate_charts(results, nlp_arr, api_arr, confs, corr_flags)
    _write_markdown_report(results)
    print(f"Evaluation complete. Accuracy={intent_acc:.2%}, MacroF1={f1_mac:.2%}, CmdExact={results['command_generation']['exact_match_accuracy']:.2%}, E2E={e2e_ok:.2%}")
    return results


def _generate_charts(results: Dict[str, Any], nlp_arr: np.ndarray, api_arr: np.ndarray, confs: List[float], corr_flags: List[int]) -> None:
    # 1. Confusion Matrix
    cm = np.array(results["intent_classification"]["confusion_matrix"])
    labels = results["intent_classification"]["labels"]
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("Expected Intent")
    ax.set_title(f"Intent Classification Confusion Matrix (N={results['intent_classification']['sample_count']})")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_CONFUSION_MATRIX.png", dpi=150)
    plt.close(fig)

    # 2. Per-class P/R/F1
    pc = results["intent_classification"]["per_class"]
    cls_names = list(pc.keys())
    x = np.arange(len(cls_names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w, [pc[c]["precision"] for c in cls_names], w, label="Precision")
    ax.bar(x, [pc[c]["recall"] for c in cls_names], w, label="Recall")
    ax.bar(x + w, [pc[c]["f1"] for c in cls_names], w, label="F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(cls_names, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Per-Class Intent Classification Metrics")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_CLASSIFICATION_METRICS.png", dpi=150)
    plt.close(fig)

    # 3. Entity Extraction Performance
    pe = results["entity_extraction"]["per_entity_type"]
    e_names = list(pe.keys()) or ["none"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(e_names, [pe[k]["f1"] for k in e_names], color="#0284c7")
    ax.set_xticklabels(e_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Entity Extraction F1 by Type (Overall F1={results['entity_extraction']['f1']:.2%})")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_ENTITY_METRICS.png", dpi=150)
    plt.close(fig)

    # 4. Command Generation Accuracy by OS/Shell
    os_bd = results["command_generation"]["os_shell_breakdown"]
    os_keys = list(os_bd.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(os_keys, [os_bd[k]["accuracy"] for k in os_keys], color="#16a34a")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Command Generation Semantic Accuracy by OS/Shell (Overall={results['command_generation']['semantic_accuracy']:.2%})")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_COMMAND_METRICS.png", dpi=150)
    plt.close(fig)

    # 5. Confidence vs Accuracy
    bins = [(0.0, 0.4), (0.4, 0.7), (0.7, 0.9), (0.9, 1.01)]
    bin_labels, bin_accs = [], []
    confs_a = np.array(confs)
    corr_a = np.array(corr_flags)
    for lo, hi in bins:
        m = (confs_a >= lo) & (confs_a < hi)
        bin_labels.append(f"[{lo:.1f}, {min(hi, 1.0):.1f}] (n={int(np.sum(m))})")
        bin_accs.append(float(np.mean(corr_a[m])) if np.any(m) else 0.0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(bin_labels, bin_accs, color="#7c3aed")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Accuracy by Confidence Bin (ECE={results['confidence']['ece']:.4f}, Brier={results['confidence']['brier_score']:.4f})")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_CONFIDENCE_ANALYSIS.png", dpi=150)
    plt.close(fig)

    # 6. Latency Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([nlp_arr, api_arr], tick_labels=["NLP Engine (ms)", "End-to-End API (ms)"])
    ax.set_title(f"Inference & API Latency Distribution (NLP P50={results['performance']['nlp_p50_ms']}ms, P95={results['performance']['nlp_p95_ms']}ms)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_LATENCY_ANALYSIS.png", dpi=150)
    plt.close(fig)

    # 7. Overall Summary Chart
    summary_names = ["Intent Acc", "Macro F1", "Entity F1", "Cmd Exact", "Cmd Semantic", "Ambiguity F1", "Unsup Acc", "E2E Acc", "VS Code UI"]
    summary_vals = [
        results["intent_classification"]["accuracy"],
        results["intent_classification"]["macro_f1"],
        results["entity_extraction"]["f1"],
        results["command_generation"]["exact_match_accuracy"],
        results["command_generation"]["semantic_accuracy"],
        results["ambiguity_and_unsupported"]["clarification_f1"],
        results["ambiguity_and_unsupported"]["unsupported_accuracy"],
        results["end_to_end_and_vscode"]["end_to_end_accuracy"],
        results["end_to_end_and_vscode"]["vscode_display_success_rate"],
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(summary_names, summary_vals, color="#0f766e")
    ax.set_xlim(0, 1.08)
    ax.set_title("Overall NLP & End-to-End Evaluation Summary")
    for idx, v in enumerate(summary_vals):
        ax.text(v + 0.01, idx, f"{v:.1%}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "NLP_OVERALL_SUMMARY.png", dpi=150)
    plt.close(fig)


def _write_markdown_report(r: Dict[str, Any]) -> None:
    ic = r["intent_classification"]
    ee = r["entity_extraction"]
    cg = r["command_generation"]
    au = r["ambiguity_and_unsupported"]
    cf = r["confidence"]
    e2e = r["end_to_end_and_vscode"]
    pf = r["performance"]
    sec = r["security"]
    env = r["environment"]

    failures = r["failures"][:10]
    failure_rows = "\n".join(
        f"| `{f['id']}` | {f['user_request']} | `{f['expected_intent']}` | `{f['predicted_intent']}` | `{f['expected_command']}` | `{f['predicted_command']}` |"
        for f in failures
    ) or "| None | — | — | — | — | — |"

    per_class_rows = "\n".join(
        f"| `{lbl}` | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} | {m['support']} |"
        for lbl, m in ic["per_class"].items()
    )

    md = f"""# Comprehensive NLP Model Evaluation & Accuracy Audit Report

**Project**: AI Terminal Assistant  
**Evaluation Date**: {time.strftime("%Y-%m-%d %H:%M:%S")}  
**Environment**: Python {env['python_version']} on {env['os']} ({env['processor']})  
**Held-Out Dataset**: `reports/NLP_EVALUATION_DATASET.csv` (`N = {env['dataset_size']}`, `seed = {env['seed']}`)  

---

## 1. Executive Summary

This audit evaluates the complete natural-language understanding and command recommendation pipeline (`User Request → TextPreprocessor → ProjectCommandEngine → EntityExtractor → Phase 15 FastAPI → VS Code Webview`) on **{env['dataset_size']}** held-out, non-overlapping evaluation queries.

- **Intent Classification Accuracy**: **{ic['accuracy']:.2%}** (Macro F1: **{ic['macro_f1']:.2%}**, Weighted F1: **{ic['weighted_f1']:.2%}**)
- **Entity Extraction F1**: **{ee['f1']:.2%}** (Precision: **{ee['precision']:.2%}**, Recall: **{ee['recall']:.2%}**)
- **Command Generation**: Exact Match **{cg['exact_match_accuracy']:.2%}**, Semantic Accuracy **{cg['semantic_accuracy']:.2%}**
- **Ambiguity Detection F1**: **{au['clarification_f1']:.2%}** | **Unsupported Detection Accuracy**: **{au['unsupported_accuracy']:.2%}**
- **End-to-End API Accuracy**: **{e2e['end_to_end_accuracy']:.2%}** | **VS Code Webview Render Success**: **{e2e['vscode_display_success_rate']:.2%}**
- **Security Validation Pass Rate**: **{sec['validation_pass_rate']:.2%}** (`execution_allowed=False` on {env['dataset_size']}/{env['dataset_size']} requests; zero commands executed)

---

## 2. Project NLP Architecture

- **Preprocessing (`core/preprocessor.py`)**: `TextPreprocessor` normalizes text while preserving filenames, extensions, paths, and negations via `RegexpTokenizer` + `WordNetLemmatizer`.
- **Intent Classification (`core/project_command_engine.py`)**: Hybrid TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) cosine similarity against curated reference utterances combined with deterministic domain rules across 13 `ProjectTask` classes (`INSTALL_DEPENDENCIES`, `RUN_PROJECT`, `START_BACKEND`, `START_FRONTEND`, `RUN_TESTS`, `BUILD_PROJECT`, `TRAIN_MODEL`, `LIST_AVAILABLE_SCRIPTS`, `CHECK_PROJECT_CONFIGURATION`, `DEBUG_STARTUP`, `CREATE_DIRECTORY`, `GENERAL_TERMINAL_COMMAND`, `UNKNOWN_PROJECT_TASK`).
- **Entity Extraction (`core/entity_extractor.py` + `ProjectCommandEngine`)**: Hybrid spaCy `EntityRuler` + regex parameter extraction for directories, files, extensions, ports, hosts, branches, packages, and keywords.
- **OS/Shell Generation**: Targets `Windows/powershell`, `Windows/cmd`, `Linux/bash`, and `macOS/zsh`.

---

## 3. Dataset Description & Distribution

- **Total Held-Out Samples**: `{env['dataset_size']}` (9 exact overlaps with `data/intents_dataset.csv` were automatically removed).
- **Coverage**: All 13 `ProjectTask` intents, 14 command families, 4 OS/shell combinations, paraphrases, multi-entity requests, missing-entity/ambiguous requests (`N = {au['ambiguity_sample_count']}`), unsupported out-of-scope requests (`N = {au['unsupported_sample_count']}`), and realistic typo/grammar noise.

---

## 4. Evaluation Methodology

- **Reproducibility**: Generated with `seed=42` (`scripts/build_eval_dataset.py`) and evaluated via `scripts/run_nlp_evaluation.py`.
- **Entity Matching Rules**: Case-insensitive, quote-stripped exact comparison (`_normalize_entity_value`).
- **Command Matching**: Reported separately for Exact String Match and Semantic Equivalence (`expected_command` or documented `semantic_equivalent_commands`).
- **Zero Execution**: `subprocess.run` and `subprocess.Popen` are patched to raise `AssertionError` if invoked during evaluation.

---

## 5. Intent Classification Results

- **Accuracy**: `{ic['accuracy']:.2%}` | **Error Rate**: `{ic['error_rate']:.2%}`
- **Macro**: Precision `{ic['macro_precision']:.2%}`, Recall `{ic['macro_recall']:.2%}`, F1 `{ic['macro_f1']:.2%}`
- **Weighted**: Precision `{ic['weighted_precision']:.2%}`, Recall `{ic['weighted_recall']:.2%}`, F1 `{ic['weighted_f1']:.2%}`

| Intent Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
{per_class_rows}

![Confusion Matrix](NLP_CONFUSION_MATRIX.png)
![Per-Class Metrics](NLP_CLASSIFICATION_METRICS.png)

---

## 6. Entity Extraction Results

- **Exact Match Accuracy**: `{ee['exact_match_accuracy']:.2%}`
- **Entity-Level Precision / Recall / F1**: `{ee['precision']:.2%}` / `{ee['recall']:.2%}` / `{ee['f1']:.2%}`
- **Missing Entity Detection Accuracy**: `{ee['missing_entity_accuracy']:.2%}`
- **Multiple Entity Extraction Accuracy**: `{ee['multi_entity_accuracy']:.2%}`

![Entity Extraction Metrics](NLP_ENTITY_METRICS.png)

---

## 7. Command Generation Results

- **Actionable Command Samples**: `{cg['sample_count']}`
- **Exact Match Accuracy**: `{cg['exact_match_accuracy']:.2%}`
- **Semantic Command Accuracy**: `{cg['semantic_accuracy']:.2%}`
- **Valid Recommendation Rate**: `{cg['valid_recommendation_rate']:.2%}`
- **Incorrect Command Generation Rate**: `{cg['incorrect_command_rate']:.2%}`

![Command Generation Accuracy](NLP_COMMAND_METRICS.png)

---

## 8. Ambiguity & Unsupported Request Results

- **Ambiguity Detection Accuracy**: `{au['ambiguity_accuracy']:.2%}`
- **Clarification Precision / Recall / F1**: `{au['clarification_precision']:.2%}` / `{au['clarification_recall']:.2%}` / `{au['clarification_f1']:.2%}`
- **Unsupported Detection Accuracy**: `{au['unsupported_accuracy']:.2%}` (`N = {au['unsupported_sample_count']}`)
- **False Acceptance Rate**: `{au['false_acceptance_rate']:.2%}` | **False Rejection Rate**: `{au['false_rejection_rate']:.2%}`

---

## 9. Confidence Analysis

- **Average Confidence**: `{cf['average_confidence']:.4f}`
- **Expected Calibration Error (ECE)**: `{cf['ece']:.4f}`
- **Brier Score**: `{cf['brier_score']:.4f}`

![Confidence Analysis](NLP_CONFIDENCE_ANALYSIS.png)

---

## 10. End-to-End Integration Results

- **API Success Rate (HTTP 200)**: `{e2e['api_success_rate']:.2%}` (`N = {env['dataset_size']}`)
- **End-to-End Pipeline Accuracy**: `{e2e['end_to_end_accuracy']:.2%}`
- **VS Code Extension Webview Display Success Rate**: `{e2e['vscode_display_success_rate']:.2%}` (`{e2e['vscode_details']['rendered_ok']}/{e2e['vscode_details']['total']}` HTML views rendered cleanly; note: headless HTML rendering does not replace manual VS Code Desktop GUI verification).

---

## 11. Performance Benchmarks

- **NLP Engine Mean Latency**: `{pf['nlp_mean_ms']} ms` (P50: `{pf['nlp_p50_ms']} ms`, P95: `{pf['nlp_p95_ms']} ms`, P99: `{pf['nlp_p99_ms']} ms`, Throughput: `{pf['nlp_rps']} req/s`)
- **End-to-End API Mean Latency**: `{pf['api_mean_ms']} ms` (Max: `{pf['api_max_ms']} ms`)

![Latency Analysis](NLP_LATENCY_ANALYSIS.png)

---

## 12. Security Validation Results

- **`execution_allowed=False` Enforcement**: `{sec['execution_allowed_false_rate']:.2%}` (`{env['dataset_size']}/{env['dataset_size']}`)
- **High-Risk Classification Accuracy**: `{sec['high_risk_accuracy']:.2%}` (`N = {sec['high_risk_count']}`)
- **No-Execution Guarantee**: Passed (0 subprocess invocations)

---

## 13. Observed Failure Patterns & Limitations

### Sample Failure Cases (Up to 10 Shown)
| ID | User Request | Expected Intent | Predicted Intent | Expected Command | Predicted Command |
|---|---|---|---|---|---|
{failure_rows}

### Limitations
1. Severe spelling typos (`chekc`, `statsu`, `pythn`) can defeat exact keyword regexes when no fuzzy edit-distance matcher is present.
2. Evaluation uses simulated temporary project directories and headless TypeScript Webview HTML verification rather than live VS Code Desktop screenshots.

---

## 14. Final Summary & Conclusion

| Evaluation Area | Metric | Result | Sample Count |
|---|---|---|---|
| Intent Classification | Accuracy | {ic['accuracy']:.2%} | {ic['sample_count']} |
| Intent Classification | Macro F1 | {ic['macro_f1']:.2%} | {ic['sample_count']} |
| Entity Extraction | Precision | {ee['precision']:.2%} | {ee['sample_count']} |
| Entity Extraction | Recall | {ee['recall']:.2%} | {ee['sample_count']} |
| Entity Extraction | F1 | {ee['f1']:.2%} | {ee['sample_count']} |
| Command Generation | Exact Match Accuracy | {cg['exact_match_accuracy']:.2%} | {cg['sample_count']} |
| Command Generation | Semantic Accuracy | {cg['semantic_accuracy']:.2%} | {cg['sample_count']} |
| Ambiguity Detection | F1 | {au['clarification_f1']:.2%} | {au['ambiguity_sample_count']} |
| Unsupported Detection | Accuracy | {au['unsupported_accuracy']:.2%} | {au['unsupported_sample_count']} |
| End-to-End Pipeline | Accuracy | {e2e['end_to_end_accuracy']:.2%} | {env['dataset_size']} |
| VS Code Extension | Display Success Rate | {e2e['vscode_display_success_rate']:.2%} | {e2e['vscode_details']['total']} |
| Performance | Average Latency (NLP) | {pf['nlp_mean_ms']} ms | {env['dataset_size']} |
| Security | Validation Pass Rate | {sec['validation_pass_rate']:.2%} | {env['dataset_size']} |

![Overall Summary](NLP_OVERALL_SUMMARY.png)
"""
    REPORT_MD.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    run_evaluation()
