from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def rpath(rel):
    return ROOT / rel
