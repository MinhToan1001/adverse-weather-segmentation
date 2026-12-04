"""Only the current four experiments belong in notebooks/; legacy builds are local."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_NOTEBOOKS = {
    'shade_b2': '01_shade_b2.ipynb',
    'paired_delta': '02_paired_delta_b2.ipynb',
    'shuffled_delta': '03_shuffled_delta_b2.ipynb',
    'absolute_weather': '04_absolute_weather_b2.ipynb',
}


def legacy_notebook(name):
    path = ROOT / 'outputs' / 'legacy_notebooks' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
