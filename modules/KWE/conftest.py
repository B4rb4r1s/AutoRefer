"""pytest: делает пакет `src` импортируемым при запуске из modules/KWE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
