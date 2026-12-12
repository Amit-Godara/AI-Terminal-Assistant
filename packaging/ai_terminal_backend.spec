# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for standalone AI Terminal Assistant backend.

Bundles app.py (supporting --api and --copilot modes), NLP models,
intents dataset, local NLTK data, and required FastAPI/Uvicorn/ML hidden imports.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(PROJECT_ROOT / "data" / "intents_dataset.csv"), "data"),
]

nltk_dir = PROJECT_ROOT / "data" / "nltk_data"
if nltk_dir.exists():
    datas.append((str(nltk_dir), "data/nltk_data"))

models_dir = PROJECT_ROOT / "models"
for model_file in [
    "intent_classifier.joblib",
    "tfidf_vectorizer.joblib",
    "label_encoder.joblib",
    "reference_embeddings.joblib",
    "model_metadata.json",
]:
    candidate = models_dir / model_file
    if candidate.exists():
        datas.append((str(candidate), "models"))

# Collect data files required by NLP libraries
for pkg in ("spacy", "thinc", "sentence_transformers"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
    "sklearn.tree._utils",
    "pydantic",
    "dotenv",
    "rich",
    "core.preprocessor",
    "core.intent_classifier",
    "core.entity_extractor",
    "core.semantic_engine",
    "core.command_generator",
    "core.command_validator",
    "core.executor",
    "utils.terminal_ui",
    "utils.history",
    "core.project_detector",
    "core.project_analyzer",
    "core.project_command_engine",
    "core.project_execution_engine",
    "core.interactive_terminal",
    "core.debugging_engine",
    "data.validator",
    "api.main",
    "services.project_service",
    "services.recommendation_service",
    "services.execution_service",
    "services.history_service",
    "services.debugging_service",
]

for pkg in ("uvicorn", "fastapi", "starlette"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

a = Analysis(
    [str(PROJECT_ROOT / "app.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "_pytest",
        "matplotlib",
        "seaborn",
        "IPython",
        "jupyter",
        "tensorflow",
        "tensorboard",
        "keras",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ai-terminal-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
