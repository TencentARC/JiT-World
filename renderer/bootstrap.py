"""Resolve every inference dependency inside this repository."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
BASE, PREP, NATIVE = ROOT/'runtime', ROOT/'encoders', ROOT/'native_h3'
sys.path[:0] = [str(p) for p in (ROOT, ROOT/'dmd', ROOT/'source', NATIVE, BASE,
                               BASE/'vendor', BASE/'code', PREP)]
