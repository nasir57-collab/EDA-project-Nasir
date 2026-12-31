"""One-click launcher: installs requirements (if missing) and starts the dashboard.
Usage:  python run.py
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

root = Path(__file__).parent
needed = {"pandas": "pandas", "numpy": "numpy", "matplotlib": "matplotlib", "seaborn": "seaborn", "streamlit": "streamlit"}
if any(importlib.util.find_spec(m) is None for m in needed):
    print("Installing requirements ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(root / "requirements.txt")])

print("Starting dashboard - it will open in your browser (Ctrl+C to stop)")
subprocess.call([sys.executable, "-m", "streamlit", "run", str(root / "app.py")], cwd=root)
