"""Hace importables los módulos de ``01_code`` sin convertir el directorio en paquete."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1] / "01_code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
