"""项目内文件的默认位置。"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
