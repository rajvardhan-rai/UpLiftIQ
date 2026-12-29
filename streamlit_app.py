"""Root entrypoint for Streamlit Community Cloud and direct `streamlit run` launches."""

import runpy
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

runpy.run_module("upliftiq.ui.app", run_name="__main__")
