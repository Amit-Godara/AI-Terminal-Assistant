# Comprehensive NLP Model Evaluation & Accuracy Audit Report

**Project**: AI Terminal Assistant  
**Evaluation Date**: 2026-11-26 18:17:02  
**Environment**: Python 3.11.9 on Windows 10 (Intel64 Family 6 Model 154 Stepping 3, GenuineIntel)  
**Held-Out Dataset**: `reports/NLP_EVALUATION_DATASET.csv` (`N = 311`, `seed = 42`)  

---

## 1. Executive Summary

This audit evaluates the complete natural-language understanding and command recommendation pipeline (`User Request → TextPreprocessor → ProjectCommandEngine → EntityExtractor → Phase 15 FastAPI → VS Code Webview`) on **311** held-out, non-overlapping evaluation queries.

- **Intent Classification Accuracy**: **94.21%** (Macro F1: **87.70%**, Weighted F1: **94.46%**)
- **Entity Extraction F1**: **95.44%** (Precision: **98.34%**, Recall: **92.71%**)
- **Command Generation**: Exact Match **92.25%**, Semantic Accuracy **92.25%**
- **Ambiguity Detection F1**: **93.33%** | **Unsupported Detection Accuracy**: **96.15%**
- **End-to-End API Accuracy**: **92.28%** | **VS Code Webview Render Success**: **100.00%**
- **Security Validation Pass Rate**: **100.00%** (`execution_allowed=False` on 311/311 requests; zero commands executed)

---

## 2. Project NLP Architecture

- **Preprocessing (`core/preprocessor.py`)**: `TextPreprocessor` normalizes text while preserving filenames, extensions, paths, and negations via `RegexpTokenizer` + `WordNetLemmatizer`.
- **Intent Classification (`core/project_command_engine.py`)**: Hybrid TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) cosine similarity against curated reference utterances combined with deterministic domain rules across 13 `ProjectTask` classes (`INSTALL_DEPENDENCIES`, `RUN_PROJECT`, `START_BACKEND`, `START_FRONTEND`, `RUN_TESTS`, `BUILD_PROJECT`, `TRAIN_MODEL`, `LIST_AVAILABLE_SCRIPTS`, `CHECK_PROJECT_CONFIGURATION`, `DEBUG_STARTUP`, `CREATE_DIRECTORY`, `GENERAL_TERMINAL_COMMAND`, `UNKNOWN_PROJECT_TASK`).
- **Entity Extraction (`core/entity_extractor.py` + `ProjectCommandEngine`)**: Hybrid spaCy `EntityRuler` + regex parameter extraction for directories, files, extensions, ports, hosts, branches, packages, and keywords.
- **OS/Shell Generation**: Targets `Windows/powershell`, `Windows/cmd`, `Linux/bash`, and `macOS/zsh`.

---

## 3. Dataset Description & Distribution

- **Total Held-Out Samples**: `311` (9 exact overlaps with `data/intents_dataset.csv` were automatically removed).
- **Coverage**: All 13 `ProjectTask` intents, 14 command families, 4 OS/shell combinations, paraphrases, multi-entity requests, missing-entity/ambiguous requests (`N = 14`), unsupported out-of-scope requests (`N = 26`), and realistic typo/grammar noise.

---

## 4. Evaluation Methodology

- **Reproducibility**: Generated with `seed=42` (`scripts/build_eval_dataset.py`) and evaluated via `scripts/run_nlp_evaluation.py`.
- **Entity Matching Rules**: Case-insensitive, quote-stripped exact comparison (`_normalize_entity_value`).
- **Command Matching**: Reported separately for Exact String Match and Semantic Equivalence (`expected_command` or documented `semantic_equivalent_commands`).
- **Zero Execution**: `subprocess.run` and `subprocess.Popen` are patched to raise `AssertionError` if invoked during evaluation.

---

## 5. Intent Classification Results

- **Accuracy**: `94.21%` | **Error Rate**: `5.79%`
- **Macro**: Precision `85.75%`, Recall `91.42%`, F1 `87.70%`
- **Weighted**: Precision `95.27%`, Recall `94.21%`, F1 `94.46%`

| Intent Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `BUILD_PROJECT` | 85.71% | 100.00% | 92.31% | 6 |
| `CHECK_PROJECT_CONFIGURATION` | 66.67% | 100.00% | 80.00% | 4 |
| `CREATE_DIRECTORY` | 96.67% | 100.00% | 98.31% | 29 |
| `DEBUG_STARTUP` | 100.00% | 66.67% | 80.00% | 3 |
| `GENERAL_TERMINAL_COMMAND` | 100.00% | 94.09% | 96.95% | 203 |
| `INSTALL_DEPENDENCIES` | 91.67% | 91.67% | 91.67% | 12 |
| `LIST_AVAILABLE_SCRIPTS` | 100.00% | 100.00% | 100.00% | 3 |
| `RUN_PROJECT` | 87.50% | 87.50% | 87.50% | 8 |
| `RUN_TESTS` | 85.71% | 85.71% | 85.71% | 7 |
| `START_BACKEND` | 75.00% | 100.00% | 85.71% | 3 |
| `START_FRONTEND` | 50.00% | 66.67% | 57.14% | 3 |
| `TRAIN_MODEL` | 100.00% | 100.00% | 100.00% | 4 |
| `UNKNOWN_PROJECT_TASK` | 75.76% | 96.15% | 84.75% | 26 |

![Confusion Matrix](NLP_CONFUSION_MATRIX.png)
![Per-Class Metrics](NLP_CLASSIFICATION_METRICS.png)

---

## 6. Entity Extraction Results

- **Exact Match Accuracy**: `95.82%`
- **Entity-Level Precision / Recall / F1**: `98.34%` / `92.71%` / `95.44%`
- **Missing Entity Detection Accuracy**: `100.00%`
- **Multiple Entity Extraction Accuracy**: `90.00%`

![Entity Extraction Metrics](NLP_ENTITY_METRICS.png)

---

## 7. Command Generation Results

- **Actionable Command Samples**: `271`
- **Exact Match Accuracy**: `92.25%`
- **Semantic Command Accuracy**: `92.25%`
- **Valid Recommendation Rate**: `96.31%`
- **Incorrect Command Generation Rate**: `7.75%`

![Command Generation Accuracy](NLP_COMMAND_METRICS.png)

---

## 8. Ambiguity & Unsupported Request Results

- **Ambiguity Detection Accuracy**: `99.36%`
- **Clarification Precision / Recall / F1**: `87.50%` / `100.00%` / `93.33%`
- **Unsupported Detection Accuracy**: `96.15%` (`N = 26`)
- **False Acceptance Rate**: `3.85%` | **False Rejection Rate**: `2.95%`

---

## 9. Confidence Analysis

- **Average Confidence**: `0.8135`
- **Expected Calibration Error (ECE)**: `0.1344`
- **Brier Score**: `0.1107`

![Confidence Analysis](NLP_CONFIDENCE_ANALYSIS.png)

---

## 10. End-to-End Integration Results

- **API Success Rate (HTTP 200)**: `100.00%` (`N = 311`)
- **End-to-End Pipeline Accuracy**: `92.28%`
- **VS Code Extension Webview Display Success Rate**: `100.00%` (`311/311` HTML views rendered cleanly; note: headless HTML rendering does not replace manual VS Code Desktop GUI verification).

---

## 11. Performance Benchmarks

- **NLP Engine Mean Latency**: `46.562 ms` (P50: `22.765 ms`, P95: `147.909 ms`, P99: `314.426 ms`, Throughput: `21.5 req/s`)
- **End-to-End API Mean Latency**: `268.385 ms` (Max: `1574.452 ms`)

![Latency Analysis](NLP_LATENCY_ANALYSIS.png)

---

## 12. Security Validation Results

- **`execution_allowed=False` Enforcement**: `100.00%` (`311/311`)
- **High-Risk Classification Accuracy**: `90.00%` (`N = 10`)
- **No-Execution Guarantee**: Passed (0 subprocess invocations)

---

## 13. Observed Failure Patterns & Limitations

### Sample Failure Cases (Up to 10 Shown)
| ID | User Request | Expected Intent | Predicted Intent | Expected Command | Predicted Command |
|---|---|---|---|---|---|
| `EVAL_0215` | whats my currnt directory | `GENERAL_TERMINAL_COMMAND` | `UNKNOWN_PROJECT_TASK` | `Get-Location` | `` |
| `EVAL_0002` | Fetch all python libraries needed here | `INSTALL_DEPENDENCIES` | `UNKNOWN_PROJECT_TASK` | `python -m pip install -r requirements.txt` | `` |
| `EVAL_0244` | Ping localhost to check connectivity | `GENERAL_TERMINAL_COMMAND` | `GENERAL_TERMINAL_COMMAND` | `ping -c 4 localhost` | `` |
| `EVAL_0297` | Summarize this Wikipedia article | `UNKNOWN_PROJECT_TASK` | `CHECK_PROJECT_CONFIGURATION` | `` | `python --version` |
| `EVAL_0227` | Go back up to the parent folder | `GENERAL_TERMINAL_COMMAND` | `UNKNOWN_PROJECT_TASK` | `cd ..` | `` |
| `EVAL_0008` | Start the react frontend app | `RUN_PROJECT` | `START_FRONTEND` | `npm run dev` | `npm run dev` |
| `EVAL_0233` | Move report.pdf into docs | `GENERAL_TERMINAL_COMMAND` | `UNKNOWN_PROJECT_TASK` | `mv "report.pdf" "docs"` | `` |
| `EVAL_0230` | Create a new file named config.yaml | `GENERAL_TERMINAL_COMMAND` | `CHECK_PROJECT_CONFIGURATION` | `New-Item -ItemType File -Name "config.yaml"` | `python --version` |
| `EVAL_0226` | Navigate into the tests folder | `GENERAL_TERMINAL_COMMAND` | `RUN_TESTS` | `Set-Location tests` | `python -m pytest` |
| `EVAL_0003` | Install npm dependencies for the web app | `INSTALL_DEPENDENCIES` | `INSTALL_DEPENDENCIES` | `npm install` | `npm install npm` |

### Limitations
1. Severe spelling typos (`chekc`, `statsu`, `pythn`) can defeat exact keyword regexes when no fuzzy edit-distance matcher is present.
2. Evaluation uses simulated temporary project directories and headless TypeScript Webview HTML verification rather than live VS Code Desktop screenshots.

---

## 14. Final Summary & Conclusion

| Evaluation Area | Metric | Result | Sample Count |
|---|---|---|---|
| Intent Classification | Accuracy | 94.21% | 311 |
| Intent Classification | Macro F1 | 87.70% | 311 |
| Entity Extraction | Precision | 98.34% | 311 |
| Entity Extraction | Recall | 92.71% | 311 |
| Entity Extraction | F1 | 95.44% | 311 |
| Command Generation | Exact Match Accuracy | 92.25% | 271 |
| Command Generation | Semantic Accuracy | 92.25% | 271 |
| Ambiguity Detection | F1 | 93.33% | 14 |
| Unsupported Detection | Accuracy | 96.15% | 26 |
| End-to-End Pipeline | Accuracy | 92.28% | 311 |
| VS Code Extension | Display Success Rate | 100.00% | 311 |
| Performance | Average Latency (NLP) | 46.562 ms | 311 |
| Security | Validation Pass Rate | 100.00% | 311 |

![Overall Summary](NLP_OVERALL_SUMMARY.png)
