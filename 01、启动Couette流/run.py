"""从本算例目录或任意工作目录启动计算。"""
from pathlib import Path
import sys

case_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(case_dir.parent))
from common.runner import main

if __name__ == "__main__":
    main(case_dir)
