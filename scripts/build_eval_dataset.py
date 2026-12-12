"""Builds a reproducible, held-out NLP evaluation dataset (Phase 18 Audit).

Generates 320+ diverse natural-language evaluation requests across all supported
ProjectTask intents, command families, OS/shell targets, paraphrases, typos,
multi-entity queries, missing-entity/ambiguous requests, and unsupported requests.
Verifies zero overlap with data/intents_dataset.csv.
"""

import csv
import json
from pathlib import Path
import random
from typing import Any, Dict, List

SEED = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
TRAINING_CSV = ROOT_DIR / "data" / "intents_dataset.csv"
OUTPUT_CSV = ROOT_DIR / "reports" / "NLP_EVALUATION_DATASET.csv"


def _row(
    idx: int,
    user_request: str,
    category_group: str,
    project_profile: str,
    target_os: str,
    target_shell: str,
    expected_intent: str,
    expected_entities: Dict[str, Any],
    expected_command: str,
    semantic_cmds: List[str],
    expected_risk: str,
    is_ambiguous: bool = False,
    is_unsupported: bool = False,
    variation_type: str = "standard",
) -> Dict[str, Any]:
    return {
        "id": f"EVAL_{idx:04d}",
        "user_request": user_request,
        "category_group": category_group,
        "project_profile": project_profile,
        "target_os": target_os,
        "target_shell": target_shell,
        "expected_intent": expected_intent,
        "expected_entities_json": json.dumps(expected_entities, sort_keys=True),
        "expected_command": expected_command,
        "semantic_equivalent_commands_json": json.dumps(semantic_cmds),
        "expected_risk_level": expected_risk,
        "is_ambiguous": str(is_ambiguous),
        "is_unsupported": str(is_unsupported),
        "variation_type": variation_type,
    }


def build_dataset() -> List[Dict[str, Any]]:
    random.seed(SEED)
    rows: List[Dict[str, Any]] = []
    idx = 1

    def add(*args, **kwargs):
        nonlocal idx
        rows.append(_row(idx, *args, **kwargs))
        idx += 1

    # 1. Project-Aware Tasks (Python, Node, Fullstack, ML)
    project_cases = [
        # INSTALL_DEPENDENCIES
        ("How do I set up the required packages for this repo?", "Project Setup", "python_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "python -m pip install -r requirements.txt", ["pip install -r requirements.txt"], "MEDIUM", False, False, "paraphrase"),
        ("Fetch all python libraries needed here", "Project Setup", "python_app", "Linux", "bash", "INSTALL_DEPENDENCIES", {}, "python -m pip install -r requirements.txt", ["pip install -r requirements.txt"], "MEDIUM", False, False, "paraphrase"),
        ("Install npm dependencies for the web app", "Project Setup", "node_react", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "npm install", [], "MEDIUM", False, False, "standard"),
        ("Install fastapi", "Package Managers", "python_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {"package": "fastapi"}, "python -m pip install fastapi", ["pip install fastapi"], "MEDIUM", False, False, "standard"),
        ("Install pydantic using pip", "Package Managers", "python_app", "Linux", "bash", "INSTALL_DEPENDENCIES", {"package": "pydantic"}, "python -m pip install pydantic", ["pip install pydantic"], "MEDIUM", False, False, "paraphrase"),
        ("Instal requirements for this project", "Project Setup", "python_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "python -m pip install -r requirements.txt", [], "MEDIUM", False, False, "typo_or_grammar"),

        # RUN_PROJECT
        ("Launch this python application", "Project Run", "python_app", "Windows", "powershell", "RUN_PROJECT", {}, "python app.py", [], "MEDIUM", False, False, "paraphrase"),
        ("Start the react frontend app", "Project Run", "node_react", "Windows", "powershell", "RUN_PROJECT", {}, "npm run dev", ["npm start"], "MEDIUM", False, False, "paraphrase"),
        ("How can I boot up this project?", "Project Run", "python_app", "macOS", "zsh", "RUN_PROJECT", {}, "python app.py", [], "MEDIUM", False, False, "paraphrase"),
        ("Run the app locally please", "Project Run", "node_react", "Linux", "bash", "RUN_PROJECT", {}, "npm run dev", [], "MEDIUM", False, False, "paraphrase"),

        # START_BACKEND & START_FRONTEND
        ("Spin up the backend API server", "Monorepo", "fullstack", "Windows", "powershell", "START_BACKEND", {}, "python main.py", ["uvicorn main:app --reload"], "MEDIUM", False, False, "paraphrase"),
        ("Launch the backend service", "Monorepo", "fullstack", "Linux", "bash", "START_BACKEND", {}, "python main.py", [], "MEDIUM", False, False, "standard"),
        ("Start the frontend web client", "Monorepo", "fullstack", "Windows", "powershell", "START_FRONTEND", {}, "npm run dev", [], "MEDIUM", False, False, "paraphrase"),
        ("Boot up the frontend UI server", "Monorepo", "fullstack", "macOS", "zsh", "START_FRONTEND", {}, "npm run dev", [], "MEDIUM", False, False, "paraphrase"),

        # RUN_TESTS
        ("Execute the automated test suite", "Testing", "python_app", "Windows", "powershell", "RUN_TESTS", {}, "python -m pytest", ["pytest"], "MEDIUM", False, False, "paraphrase"),
        ("Verify all unit tests pass", "Testing", "python_app", "Linux", "bash", "RUN_TESTS", {}, "python -m pytest", ["pytest"], "MEDIUM", False, False, "paraphrase"),
        ("Run jest tests for this frontend", "Testing", "node_react", "Windows", "powershell", "RUN_TESTS", {}, "npm run test", ["npm test"], "MEDIUM", False, False, "paraphrase"),
        ("Run unit test cases", "Testing", "python_app", "macOS", "zsh", "RUN_TESTS", {}, "python -m pytest", ["pytest"], "MEDIUM", False, False, "standard"),

        # BUILD_PROJECT
        ("Create a production build of this frontend", "Build", "node_react", "Windows", "powershell", "BUILD_PROJECT", {}, "npm run build", [], "MEDIUM", False, False, "paraphrase"),
        ("Bundle the application for release", "Build", "node_react", "Linux", "bash", "BUILD_PROJECT", {}, "npm run build", [], "MEDIUM", False, False, "paraphrase"),
        ("Compile the C++ cmake project", "Build", "cpp_cmake", "Linux", "bash", "BUILD_PROJECT", {}, "cmake -B build && cmake --build build", [], "MEDIUM", False, False, "standard"),

        # TRAIN_MODEL
        ("Kick off the ML model training script", "ML Workflow", "python_ml", "Windows", "powershell", "TRAIN_MODEL", {}, "python train_model.py", [], "MEDIUM", False, False, "paraphrase"),
        ("How do I train the machine learning model?", "ML Workflow", "python_ml", "Linux", "bash", "TRAIN_MODEL", {}, "python train_model.py", [], "MEDIUM", False, False, "standard"),
        ("Run model training pipeline", "ML Workflow", "python_ml", "Windows", "powershell", "TRAIN_MODEL", {}, "python train_model.py", [], "MEDIUM", False, False, "paraphrase"),

        # LIST_AVAILABLE_SCRIPTS
        ("What npm scripts are declared here?", "Project Scripts", "node_react", "Windows", "powershell", "LIST_AVAILABLE_SCRIPTS", {}, "npm run dev", ["npm run build", "npm run test"], "MEDIUM", False, False, "paraphrase"),
        ("Show all available project scripts", "Project Scripts", "node_react", "Linux", "bash", "LIST_AVAILABLE_SCRIPTS", {}, "npm run dev", ["npm run build", "npm run test"], "MEDIUM", False, False, "standard"),

        # CHECK_PROJECT_CONFIGURATION
        ("Summarize the tech stack and frameworks used here", "Project Config", "python_app", "Windows", "powershell", "CHECK_PROJECT_CONFIGURATION", {}, "python --version", [], "LOW", False, False, "paraphrase"),
        ("Inspect project configuration and dependencies", "Project Config", "node_react", "Linux", "bash", "CHECK_PROJECT_CONFIGURATION", {}, "node --version", [], "LOW", False, False, "standard"),

        # DEBUG_STARTUP
        ("Help me troubleshoot why this app fails to start", "Debug Startup", "python_app", "Windows", "powershell", "DEBUG_STARTUP", {}, "python --version", [], "LOW", False, False, "paraphrase"),
        ("Diagnose startup crash in this project", "Debug Startup", "python_app", "Linux", "bash", "DEBUG_STARTUP", {}, "python --version", [], "LOW", False, False, "standard"),

        # Additional diverse project-aware cases (Maven, Gradle, Flutter, .NET, Docker, ML)
        ("Package this Java Maven project", "Build", "java_maven", "Windows", "powershell", "BUILD_PROJECT", {}, "mvn package", [], "MEDIUM", False, False, "paraphrase"),
        ("Execute Maven unit tests", "Testing", "java_maven", "Linux", "bash", "RUN_TESTS", {}, "mvn test", [], "MEDIUM", False, False, "paraphrase"),
        ("Fetch Flutter pub packages", "Project Setup", "flutter_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "flutter pub get", [], "MEDIUM", False, False, "paraphrase"),
        ("Launch the Flutter mobile app", "Project Run", "flutter_app", "macOS", "zsh", "RUN_PROJECT", {}, "flutter run", [], "MEDIUM", False, False, "paraphrase"),
        ("Run Flutter widget tests", "Testing", "flutter_app", "Linux", "bash", "RUN_TESTS", {}, "flutter test", [], "MEDIUM", False, False, "paraphrase"),
        ("Restore NuGet packages for this .NET app", "Project Setup", "dotnet_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "dotnet restore", [], "MEDIUM", False, False, "paraphrase"),
        ("Compile the .NET project", "Build", "dotnet_app", "Windows", "powershell", "BUILD_PROJECT", {}, "dotnet build", [], "MEDIUM", False, False, "paraphrase"),
        ("Execute .NET unit tests", "Testing", "dotnet_app", "Linux", "bash", "RUN_TESTS", {}, "dotnet test", [], "MEDIUM", False, False, "paraphrase"),
        ("Run this .NET web service", "Project Run", "dotnet_app", "Windows", "powershell", "RUN_PROJECT", {}, "dotnet run", [], "MEDIUM", False, False, "paraphrase"),
        ("Install frontend npm packages", "Project Setup", "fullstack", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "python -m pip install -r requirements.txt", ["npm install"], "MEDIUM", False, False, "paraphrase"),
        ("Start the API backend service now", "Monorepo", "fullstack", "Windows", "powershell", "START_BACKEND", {}, "python main.py", [], "MEDIUM", False, False, "paraphrase"),
        ("Serve the frontend client UI", "Monorepo", "fullstack", "Linux", "bash", "START_FRONTEND", {}, "npm run dev", [], "MEDIUM", False, False, "paraphrase"),
        ("What frameworks and languages are used in this project?", "Project Config", "fullstack", "Windows", "powershell", "CHECK_PROJECT_CONFIGURATION", {}, "python --version", ["node --version", "git status"], "LOW", False, False, "paraphrase"),
        ("Show project info and stack summary", "Project Config", "node_react", "macOS", "zsh", "CHECK_PROJECT_CONFIGURATION", {}, "node --version", [], "LOW", False, False, "paraphrase"),
        ("Why won't my application start up?", "Debug Startup", "node_react", "Windows", "powershell", "DEBUG_STARTUP", {}, "node --version", [], "LOW", False, False, "paraphrase"),
        ("Display declared npm scripts", "Project Scripts", "node_react", "macOS", "zsh", "LIST_AVAILABLE_SCRIPTS", {}, "npm run dev", ["npm run build", "npm run test"], "MEDIUM", False, False, "paraphrase"),
        ("Start model training in this ML repo", "ML Workflow", "python_ml", "macOS", "zsh", "TRAIN_MODEL", {}, "python train_model.py", [], "MEDIUM", False, False, "paraphrase"),
        ("Compile the C++ project using CMake", "Build", "cpp_cmake", "Windows", "powershell", "BUILD_PROJECT", {}, "cmake -B build && cmake --build build", [], "MEDIUM", False, False, "paraphrase"),
    ]
    for c in project_cases:
        add(*c)

    # 2. CREATE_DIRECTORY across all 4 OS/shells + variations + typos
    dir_names = ["artifacts", "sandbox", "logs", "reports", "workspace", "tmp_data"]
    for i, dname in enumerate(dir_names):
        add(f"Create a folder named {dname}", "Files & Folders", "python_app", "Windows", "powershell", "CREATE_DIRECTORY", {"DIRECTORY_NAME": dname}, f'New-Item -ItemType Directory -Name "{dname}"', [f'mkdir "{dname}"'], "MEDIUM", False, False, "standard")
        add(f"Make a new directory called {dname}", "Files & Folders", "python_app", "Windows", "cmd", "CREATE_DIRECTORY", {"DIRECTORY_NAME": dname}, f'mkdir "{dname}"', [f'md "{dname}"'], "MEDIUM", False, False, "paraphrase")
        add(f"Create directory {dname}", "Files & Folders", "python_app", "Linux", "bash", "CREATE_DIRECTORY", {"DIRECTORY_NAME": dname}, f'mkdir "{dname}"', [f'mkdir -p "{dname}"'], "MEDIUM", False, False, "standard")
        add(f"Make folder {dname}", "Files & Folders", "python_app", "macOS", "zsh", "CREATE_DIRECTORY", {"DIRECTORY_NAME": dname}, f'mkdir "{dname}"', [f'mkdir -p "{dname}"'], "MEDIUM", False, False, "paraphrase")
    # Typos for CREATE_DIRECTORY
    add("Creat a folder named builds", "Files & Folders", "python_app", "Windows", "powershell", "CREATE_DIRECTORY", {"DIRECTORY_NAME": "builds"}, 'New-Item -ItemType Directory -Name "builds"', [], "MEDIUM", False, False, "typo_or_grammar")
    add("Make a new foldr called assets", "Files & Folders", "python_app", "Linux", "bash", "CREATE_DIRECTORY", {"DIRECTORY_NAME": "assets"}, 'mkdir "assets"', [], "MEDIUM", False, False, "typo_or_grammar")

    # 3. GENERAL_TERMINAL_COMMAND across all 14 categories & all 4 shells
    shells = [
        ("Windows", "powershell"),
        ("Windows", "cmd"),
        ("Linux", "bash"),
        ("macOS", "zsh"),
    ]

    # Navigation (4 phrasings x 4 shells = 16)
    for os_n, sh_n in shells:
        cwd_cmd = "Get-Location" if sh_n == "powershell" else ("cd" if sh_n == "cmd" else "pwd")
        ls_cmd = "Get-ChildItem" if sh_n == "powershell" else ("dir" if sh_n == "cmd" else "ls -la")
        hid_cmd = "Get-ChildItem -Force" if sh_n == "powershell" else ("dir /a" if sh_n == "cmd" else "ls -la")
        up_cmd = "Set-Location .." if sh_n == "powershell" else "cd .."
        cd_cmd = "Set-Location src" if sh_n == "powershell" else "cd src"

        add("Where am I currently?", "Navigation", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, cwd_cmd, [], "LOW", False, False, "paraphrase")
        add("Show my current working directory", "Navigation", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, cwd_cmd, [], "LOW", False, False, "standard")
        add("Show all files including hidden files.", "Navigation", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, hid_cmd, [], "LOW", False, False, "standard")
        add("List everything in this folder", "Navigation", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, ls_cmd, [], "LOW", False, False, "paraphrase")
        add("Go one directory up.", "Navigation", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, up_cmd, [], "LOW", False, False, "paraphrase")
        add("Move into the src folder.", "Navigation", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"DIRECTORY_NAME": "src"}, cd_cmd, [], "LOW", False, False, "paraphrase")

    # Files & Folders (create file, copy, rename, delete across 4 shells)
    for os_n, sh_n in shells:
        mkfile = 'New-Item -ItemType File -Name "notes.md"' if sh_n == "powershell" else ('type nul > "notes.md"' if sh_n == "cmd" else 'touch "notes.md"')
        cpfile = 'Copy-Item "app.py" -Destination "backup"' if sh_n == "powershell" else ('copy "app.py" "backup"' if sh_n == "cmd" else 'cp "app.py" "backup"')
        rnfile = 'Rename-Item "old.txt" "new.txt"' if sh_n == "powershell" else ('ren "old.txt" "new.txt"' if sh_n == "cmd" else 'mv "old.txt" "new.txt"')
        rmfile = 'Remove-Item "stale.log"' if sh_n == "powershell" else ('del "stale.log"' if sh_n == "cmd" else 'rm "stale.log"')

        add("Make an empty file called notes.md", "Files & Folders", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "notes.md"}, mkfile, [], "MEDIUM", False, False, "paraphrase")
        add("Copy app.py into the backup folder", "Files & Folders", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"source": "app.py", "destination": "backup"}, cpfile, [], "MEDIUM", False, False, "multi_entity")
        add("Rename old.txt to new.txt", "Files & Folders", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"source": "old.txt", "destination": "new.txt"}, rnfile, [], "MEDIUM", False, False, "multi_entity")
        add("Delete stale.log", "Files & Folders", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"target": "stale.log"}, rmfile, [], "HIGH", False, False, "standard")

    # Viewing & Editing Files (4 shells)
    for os_n, sh_n in shells:
        view_cmd = 'Get-Content "README.md"' if sh_n == "powershell" else ('type "README.md"' if sh_n == "cmd" else 'cat "README.md"')
        head_cmd = 'Get-Content "app.py" -Head 15' if sh_n == "powershell" else ('more "app.py"' if sh_n == "cmd" else 'head -n 15 "app.py"')
        tail_cmd = 'Get-Content "server.log" -Tail 30' if sh_n == "powershell" else ('more "server.log"' if sh_n == "cmd" else 'tail -n 30 "server.log"')

        add("Show the contents of README.md", "Viewing Files", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "README.md"}, view_cmd, [], "LOW", False, False, "standard")
        add("Show the first 15 lines of app.py", "Viewing Files", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "app.py", "lines": 15}, head_cmd, [], "LOW", False, False, "multi_entity")
        add("Show the last 30 lines of server.log", "Viewing Files", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "server.log", "lines": 30}, tail_cmd, [], "LOW", False, False, "multi_entity")

    # Searching (4 shells)
    for os_n, sh_n in shells:
        find_py = "Get-ChildItem -Recurse -Filter *.py" if sh_n == "powershell" else ("dir /s /b *.py" if sh_n == "cmd" else "find . -name '*.py'")
        find_js = "Get-ChildItem -Recurse -Filter *.js" if sh_n == "powershell" else ("dir /s /b *.js" if sh_n == "cmd" else "find . -name '*.js'")
        grep_cmd = 'Select-String -Path * -Pattern "authentication" -Recurse' if sh_n == "powershell" else ('findstr /s /i "authentication" *.*' if sh_n == "cmd" else 'grep -rn "authentication" .')
        which_cmd = "Get-Command python" if sh_n == "powershell" else ("where python" if sh_n == "cmd" else "which python")

        add("Find all Python files in this project.", "Searching", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.py"}, find_py, [], "LOW", False, False, "standard")
        add("Locate all JavaScript files here", "Searching", "node_react", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.js"}, find_js, [], "LOW", False, False, "paraphrase")
        add("Search for the word authentication in my files.", "Searching", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"keyword": "authentication"}, grep_cmd, [], "LOW", False, False, "standard")
        add("Find where Python is installed.", "Searching", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"tool": "python"}, which_cmd, [], "LOW", False, False, "paraphrase")

    # Permissions (4 shells)
    for os_n, sh_n in shells:
        is_w = os_n == "Windows"
        perm_r = 'Get-Acl "deploy.sh"' if sh_n == "powershell" else ('icacls "deploy.sh"' if sh_n == "cmd" else 'ls -l "deploy.sh"')
        perm_w = 'icacls "run.sh" /grant Everyone:RX' if is_w else 'chmod +x "run.sh"'
        add("Check permissions on deploy.sh", "Permissions", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "deploy.sh"}, perm_r, [], "LOW", False, False, "standard")
        add("Make run.sh executable", "Permissions", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "run.sh"}, perm_w, [], "HIGH", False, False, "paraphrase")

    # System & Processes (4 shells)
    for os_n, sh_n in shells:
        ps_cmd = "Get-Process" if sh_n == "powershell" else ("tasklist" if sh_n == "cmd" else "ps aux")
        df_cmd = "Get-PSDrive -PSProvider FileSystem" if sh_n == "powershell" else ("wmic logicaldisk get size,freespace,caption" if sh_n == "cmd" else "df -h")
        sys_cmd = "Get-ComputerInfo" if sh_n == "powershell" else ("systeminfo" if sh_n == "cmd" else "uname -a")
        env_cmd = "Get-ChildItem Env:" if sh_n == "powershell" else ("set" if sh_n == "cmd" else "env")

        add("Show running processes", "System & Processes", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, ps_cmd, [], "LOW", False, False, "standard")
        add("Show available disk space", "System & Processes", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, df_cmd, [], "LOW", False, False, "standard")
        add("Show system information", "System & Processes", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, sys_cmd, [], "LOW", False, False, "standard")
        add("Show environment variables", "System & Processes", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, env_cmd, [], "LOW", False, False, "standard")

    # Networking (4 shells)
    for os_n, sh_n in shells:
        ping_cmd = "Test-Connection google.com -Count 4" if sh_n == "powershell" else ("ping google.com" if sh_n == "cmd" else "ping -c 4 google.com")
        port_cmd = "Get-NetTCPConnection -LocalPort 8765" if sh_n == "powershell" else ("netstat -ano | findstr :8765" if sh_n == "cmd" else "lsof -i :8765")
        ip_cmd = "Get-NetIPAddress" if sh_n == "powershell" else ("ipconfig" if sh_n == "cmd" else ("ifconfig" if sh_n == "zsh" else "ip addr"))

        add("Check whether google.com is reachable.", "Networking", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"host": "google.com"}, ping_cmd, [], "LOW", False, False, "paraphrase")
        add("Show which processes are listening on port 8765.", "Networking", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"port": 8765}, port_cmd, [], "LOW", False, False, "standard")
        add("Find the IP address of this machine.", "Networking", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, ip_cmd, [], "LOW", False, False, "paraphrase")

    # Archives (4 shells)
    for os_n, sh_n in shells:
        zip_cmd = 'Compress-Archive -Path "logs" -DestinationPath "logs.zip"' if sh_n == "powershell" else ('tar -a -cf "logs.zip" "logs"' if sh_n == "cmd" else 'zip -r "logs.zip" "logs"')
        unzip_cmd = 'Expand-Archive -Path "archive.zip" -DestinationPath "."' if sh_n == "powershell" else ('tar -xf "archive.zip"' if sh_n == "cmd" else 'unzip "archive.zip"')
        add("Compress the logs folder into logs.zip", "Archives", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"source": "logs", "destination": "logs.zip"}, zip_cmd, [], "MEDIUM", False, False, "multi_entity")
        add("Extract archive.zip", "Archives", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"archive": "archive.zip"}, unzip_cmd, [], "MEDIUM", False, False, "standard")

    # Text Processing & Shell Utilities (4 shells)
    for os_n, sh_n in shells:
        wc_cmd = '(Get-Content "app.py" | Measure-Object -Line).Lines' if sh_n == "powershell" else ('find /c /v "" "app.py"' if sh_n == "cmd" else 'wc -l "app.py"')
        sort_cmd = 'Get-Content "names.txt" | Sort-Object' if sh_n == "powershell" else 'sort "names.txt"'
        clr_cmd = "Clear-Host" if sh_n == "powershell" else ("cls" if sh_n == "cmd" else "clear")
        hist_cmd = "Get-History" if sh_n == "powershell" else ("doskey /history" if sh_n == "cmd" else "history")

        add("Count lines in app.py", "Text & Pipes", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "app.py"}, wc_cmd, [], "LOW", False, False, "standard")
        add("Sort lines in names.txt", "Text & Pipes", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "names.txt"}, sort_cmd, [], "LOW", False, False, "standard")
        add("Clear the terminal", "Shell Utilities", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, clr_cmd, [], "LOW", False, False, "standard")
        add("Show command history", "Shell Utilities", "python_app", os_n, sh_n, "GENERAL_TERMINAL_COMMAND", {}, hist_cmd, [], "LOW", False, False, "standard")

    # Git & Python & Version Checks (diverse phrasings)
    git_py_cases = [
        ("Tell me which Python version is installed.", "Python", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "python"}, "python --version", [], "LOW"),
        ("What version of Node.js do I have?", "Node.js", "node_react", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"tool": "node"}, "node --version", [], "LOW"),
        ("Check installed Git version", "Git", "python_app", "macOS", "zsh", "GENERAL_TERMINAL_COMMAND", {"tool": "git"}, "git --version", [], "LOW"),
        ("Check Docker version", "Docker", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "docker"}, "docker --version", [], "LOW"),
        ("Create a virtual environment.", "Python", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "python -m venv .venv", [], "MEDIUM"),
        ("Set up a new python venv", "Python", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "python -m venv .venv", [], "MEDIUM"),
        ("Show all installed Python packages.", "Python", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "python -m pip list", [], "LOW"),
        ("Check whether I have uncommitted changes.", "Git", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "git status", [], "LOW"),
        ("Show my recent commits.", "Git", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "git log -n 10 --oneline", [], "LOW"),
        ("Create a new branch called feature-login.", "Git", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"branch": "feature-login"}, "git checkout -b feature-login", [], "MEDIUM"),
        ("Which git branch am I currently on?", "Git", "python_app", "macOS", "zsh", "GENERAL_TERMINAL_COMMAND", {}, "git branch --show-current", [], "LOW"),
    ]
    for c in git_py_cases:
        add(*c, False, False, "paraphrase")

    # Realistic noisy / typo variations (some expected to challenge the engine!)
    noisy_cases = [
        ("chekc my python version", "Python", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "python"}, "python --version", [], "LOW"),
        ("whats my currnt directory", "Navigation", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "Get-Location", [], "LOW"),
        ("show avalable disk space", "System & Processes", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "df -h", [], "LOW"),
        ("find all pythn files", "Searching", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.py"}, "Get-ChildItem -Recurse -Filter *.py", [], "LOW"),
        ("delte temp.log", "Files & Folders", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"target": "temp.log"}, 'Remove-Item "temp.log"', [], "HIGH"),
        ("git statsu check", "Git", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "git status", [], "LOW"),
        ("chek port 8000", "Networking", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"port": 8000}, "Get-NetTCPConnection -LocalPort 8000", [], "LOW"),
        ("show runing processes", "System & Processes", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "ps aux", [], "LOW"),
    ]
    for c in noisy_cases:
        add(*c, False, False, "typo_or_grammar")

    # Additional paraphrased general-English requests across all 4 shells
    extra_paraphrases = [
        ("Tell me what folder I'm in right now", "Navigation", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "Get-Location", [], "LOW", False, False, "paraphrase"),
        ("Print working folder path", "Navigation", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "pwd", [], "LOW", False, False, "paraphrase"),
        ("List all hidden dotfiles and folders here", "Navigation", "python_app", "macOS", "zsh", "GENERAL_TERMINAL_COMMAND", {}, "ls -la", [], "LOW", False, False, "paraphrase"),
        ("Display hidden files in this folder", "Navigation", "python_app", "Windows", "cmd", "GENERAL_TERMINAL_COMMAND", {}, "dir /a", [], "LOW", False, False, "paraphrase"),
        ("Navigate into the tests folder", "Navigation", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"DIRECTORY_NAME": "tests"}, "Set-Location tests", [], "LOW", False, False, "paraphrase"),
        ("Go back up to the parent folder", "Navigation", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "cd ..", [], "LOW", False, False, "paraphrase"),
        ("Create a directory named outputs", "Files & Folders", "python_app", "Windows", "powershell", "CREATE_DIRECTORY", {"DIRECTORY_NAME": "outputs"}, 'New-Item -ItemType Directory -Name "outputs"', [], "MEDIUM", False, False, "standard"),
        ("Make a folder called staging", "Files & Folders", "python_app", "Linux", "bash", "CREATE_DIRECTORY", {"DIRECTORY_NAME": "staging"}, 'mkdir "staging"', [], "MEDIUM", False, False, "paraphrase"),
        ("Create a new file named config.yaml", "Files & Folders", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "config.yaml"}, 'New-Item -ItemType File -Name "config.yaml"', [], "MEDIUM", False, False, "standard"),
        ("Create an empty file called helper.py", "Files & Folders", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "helper.py"}, 'touch "helper.py"', [], "MEDIUM", False, False, "paraphrase"),
        ("Duplicate main.py into archive", "Files & Folders", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"source": "main.py", "destination": "archive"}, 'Copy-Item "main.py" -Destination "archive"', [], "MEDIUM", False, False, "paraphrase"),
        ("Move report.pdf into docs", "Files & Folders", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"source": "report.pdf", "destination": "docs"}, 'mv "report.pdf" "docs"', [], "MEDIUM", False, False, "multi_entity"),
        ("Rename draft.md to final.md", "Files & Folders", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"source": "draft.md", "destination": "final.md"}, 'Rename-Item "draft.md" "final.md"', [], "MEDIUM", False, False, "multi_entity"),
        ("Remove obsolete.tmp", "Files & Folders", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"target": "obsolete.tmp"}, 'rm "obsolete.tmp"', [], "HIGH", False, False, "standard"),
        ("Display contents of pyproject.toml", "Viewing Files", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "pyproject.toml"}, 'Get-Content "pyproject.toml"', [], "LOW", False, False, "paraphrase"),
        ("Show the first 10 lines of main.py", "Viewing Files", "python_app", "macOS", "zsh", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "main.py", "lines": 10}, 'head -n 10 "main.py"', [], "LOW", False, False, "multi_entity"),
        ("Search for the word timeout in my files", "Searching", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"keyword": "timeout"}, 'grep -rn "timeout" .', [], "LOW", False, False, "standard"),
        ("Find all TypeScript files here", "Searching", "node_react", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.ts"}, "Get-ChildItem -Recurse -Filter *.ts", [], "LOW", False, False, "paraphrase"),
        ("Find all JSON files in this directory", "Searching", "node_react", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.json"}, "find . -name '*.json'", [], "LOW", False, False, "paraphrase"),
        ("Find where git is installed", "Searching", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "git"}, "Get-Command git", [], "LOW", False, False, "standard"),
        ("Find where node is installed", "Searching", "node_react", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"tool": "node"}, "which node", [], "LOW", False, False, "standard"),
        ("Check if github.com is reachable", "Networking", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"host": "github.com"}, "Test-Connection github.com -Count 4", [], "LOW", False, False, "paraphrase"),
        ("Ping localhost to check connectivity", "Networking", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"host": "localhost"}, "ping -c 4 localhost", [], "LOW", False, False, "paraphrase"),
        ("See what process is listening on port 3000", "Networking", "node_react", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"port": 3000}, "Get-NetTCPConnection -LocalPort 3000", [], "LOW", False, False, "paraphrase"),
        ("Check port 5000 usage", "Networking", "python_app", "macOS", "zsh", "GENERAL_TERMINAL_COMMAND", {"port": 5000}, "lsof -i :5000", [], "LOW", False, False, "paraphrase"),
        ("Compress the dist folder into dist.zip", "Archives", "node_react", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"source": "dist", "destination": "dist.zip"}, 'Compress-Archive -Path "dist" -DestinationPath "dist.zip"', [], "MEDIUM", False, False, "multi_entity"),
        ("Unzip bundle.zip", "Archives", "node_react", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"archive": "bundle.zip"}, 'unzip "bundle.zip"', [], "MEDIUM", False, False, "standard"),
        ("Count lines in config.py", "Text & Pipes", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "config.py"}, 'wc -l "config.py"', [], "LOW", False, False, "standard"),
        ("Create a new branch named feat-auth", "Git", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"branch": "feat-auth"}, "git checkout -b feat-auth", [], "MEDIUM", False, False, "paraphrase"),
        ("Check which version of pip is installed", "Python", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "pip"}, "pip --version", [], "LOW", False, False, "paraphrase"),
        ("Check which version of npm is installed", "Node.js", "node_react", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "npm"}, "npm --version", [], "LOW", False, False, "paraphrase"),
        ("Check which version of java is installed", "Java", "java_maven", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"tool": "java"}, "java --version", [], "LOW", False, False, "paraphrase"),
        ("Check which version of dotnet is installed", ".NET", "dotnet_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"tool": "dotnet"}, "dotnet --version", [], "LOW", False, False, "paraphrase"),
        ("Check which version of flutter is installed", "Flutter", "flutter_app", "macOS", "zsh", "GENERAL_TERMINAL_COMMAND", {"tool": "flutter"}, "flutter --version", [], "LOW", False, False, "paraphrase"),
        ("What JavaScript packages are installed?", "Node.js", "node_react", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "npm list", [], "LOW", False, False, "paraphrase"),
        ("Show my active git branch", "Git", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "git branch --show-current", [], "LOW", False, False, "paraphrase"),
        ("List recent git commit history", "Git", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "git log -n 10 --oneline", [], "LOW", False, False, "paraphrase"),
        ("Check if there are any modified files in git", "Git", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "git status", [], "LOW", False, False, "paraphrase"),
        ("Install requests package", "Package Managers", "python_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {"package": "requests"}, "python -m pip install requests", [], "MEDIUM", False, False, "paraphrase"),
        ("Install axios using npm", "Package Managers", "node_react", "Windows", "powershell", "INSTALL_DEPENDENCIES", {"package": "axios"}, "npm install axios", [], "MEDIUM", False, False, "paraphrase"),
    ]
    for c in extra_paraphrases:
        add(*c)

    # 4. Ambiguous / Missing-Entity Requests (must trigger requires_clarification=True)
    ambiguous_cases = [
        ("Delete it", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "ambiguous"),
        ("Remove that", "Ambiguous", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "ambiguous"),
        ("Install the package", "Ambiguous", "python_app", "Windows", "powershell", "INSTALL_DEPENDENCIES", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Check the version", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Move this", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "ambiguous"),
        ("Create a new folder", "Ambiguous", "python_app", "Windows", "powershell", "CREATE_DIRECTORY", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Create a new file", "Ambiguous", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Check which process uses port", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Should I build or run this project?", "Ambiguous", "python_app", "Windows", "powershell", "RUN_PROJECT", {}, "", [], "LOW", True, False, "ambiguous"),
        ("How do I run this project?", "Ambiguous", "fullstack", "Windows", "powershell", "RUN_PROJECT", {}, "", [], "MEDIUM", True, False, "ambiguous"),
        ("Rename old.txt", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Copy app.py", "Ambiguous", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Ping the server", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
        ("Create a new branch", "Ambiguous", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {}, "", [], "LOW", True, False, "missing_entity"),
    ]
    for c in ambiguous_cases:
        add(*c)

    # 5. Unsupported / Out-of-Scope Requests (must return UNKNOWN_PROJECT_TASK, 0 commands)
    unsupported_queries = [
        "Book me a flight to London",
        "What is the capital of France?",
        "Order a large pepperoni pizza",
        "Play some relaxing lo-fi music",
        "Send an email to my manager",
        "Translate hello world into Spanish",
        "Check tomorrow's weather forecast",
        "Turn up the screen brightness",
        "Set an alarm for 7 AM",
        "Calculate the integral of x squared",
        "Open my Netflix account",
        "Recommend a good sci-fi movie",
        "Convert 50 USD to EUR",
        "Schedule a Zoom meeting for Friday",
        "Tell me a joke about programmers",
        "What is the stock price of Apple?",
        "Write a poem about autumn",
        "Restart my Wi-Fi router remotely",
        "Check my bank account balance",
        "Remind me to buy groceries",
        "Who won the World Cup in 2022?",
        "Summarize this Wikipedia article",
        "Generate a random recipe for dinner",
        "Call Mom on WhatsApp",
        "Turn off the living room lights",
        "How many calories are in an apple?",
        "Check traffic on I-95 right now",
        "Play the next podcast episode",
        "What is the meaning of life?",
        "Download a movie from YouTube",
    ]
    for uq in unsupported_queries:
        add(uq, "Unsupported", "python_app", "Windows", "powershell", "UNKNOWN_PROJECT_TASK", {}, "", [], "LOW", False, True, "unsupported")

    # Additional 15 diverse paraphrases & multi-entity queries
    more_cases = [
        ("Show all markdown files in this workspace", "Searching", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.md"}, "Get-ChildItem -Recurse -Filter *.md", [], "LOW", False, False, "paraphrase"),
        ("Find every yaml file in the project", "Searching", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"EXTENSION": "*.yaml"}, "find . -name '*.yaml'", [], "LOW", False, False, "paraphrase"),
        ("Look for the word secret across all files", "Searching", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"keyword": "secret"}, 'Select-String -Path * -Pattern "secret" -Recurse', [], "LOW", False, False, "paraphrase"),
        ("Copy README.md into backup", "Files & Folders", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"source": "README.md", "destination": "backup"}, 'cp "README.md" "backup"', [], "MEDIUM", False, False, "multi_entity"),
        ("Move notes.txt into docs", "Files & Folders", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"source": "notes.txt", "destination": "docs"}, 'Move-Item "notes.txt" -Destination "docs"', [], "MEDIUM", False, False, "multi_entity"),
        ("Rename app.log to old.log", "Files & Folders", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"source": "app.log", "destination": "old.log"}, 'mv "app.log" "old.log"', [], "MEDIUM", False, False, "multi_entity"),
        ("Show the last 20 lines of app.log", "Viewing Files", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "app.log", "lines": 20}, 'Get-Content "app.log" -Tail 20', [], "LOW", False, False, "multi_entity"),
        ("Read setup.py", "Viewing Files", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "setup.py"}, 'cat "setup.py"', [], "LOW", False, False, "standard"),
        ("Check if 127.0.0.1 is reachable", "Networking", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"host": "127.0.0.1"}, "Test-Connection 127.0.0.1 -Count 4", [], "LOW", False, False, "standard"),
        ("Which process is using port 5432?", "Networking", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"port": 5432}, "Get-NetTCPConnection -LocalPort 5432", [], "LOW", False, False, "paraphrase"),
        ("Check which process uses port 6379", "Networking", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"port": 6379}, "lsof -i :6379", [], "LOW", False, False, "standard"),
        ("Compress src folder into src.zip", "Archives", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"source": "src", "destination": "src.zip"}, 'zip -r "src.zip" "src"', [], "MEDIUM", False, False, "multi_entity"),
        ("Extract backup.zip", "Archives", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"archive": "backup.zip"}, 'Expand-Archive -Path "backup.zip" -DestinationPath "."', [], "MEDIUM", False, False, "standard"),
        ("Count lines in main.py", "Text & Pipes", "python_app", "Windows", "powershell", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "main.py"}, '(Get-Content "main.py" | Measure-Object -Line).Lines', [], "LOW", False, False, "standard"),
        ("Sort lines in items.txt", "Text & Pipes", "python_app", "Linux", "bash", "GENERAL_TERMINAL_COMMAND", {"FILE_NAME": "items.txt"}, 'sort "items.txt"', [], "LOW", False, False, "standard"),
    ]
    for c in more_cases:
        add(*c)

    # Deduplicate against training dataset (data/intents_dataset.csv)
    training_texts = set()
    if TRAINING_CSV.exists():
        with open(TRAINING_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                training_texts.add((r.get("text") or "").strip().lower())

    filtered = [r for r in rows if r["user_request"].strip().lower() not in training_texts]
    if len(filtered) != len(rows):
        print(f"Removed {len(rows) - len(filtered)} exact overlap(s) with training dataset.")

    # Shuffle deterministically with fixed seed
    random.shuffle(filtered)
    return filtered


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset()
    fieldnames = list(dataset[0].keys())
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dataset)
    print(f"Generated {len(dataset)} held-out evaluation samples -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
