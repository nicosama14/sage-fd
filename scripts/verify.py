"""Check integrity, selection, region proposals and native waveform examples."""
import sys
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from xgsfd.cli import main
if __name__ == '__main__':
    raise SystemExit(main('verify'))
