"""GLP-1 Evidence Investigator."""

import os

# WHY: on Windows with Anaconda, PyTorch (from pip) and Anaconda's numpy/MKL each ship
# their own copy of Intel's OpenMP runtime (libiomp5md.dll). Loading both kills the Python
# kernel with "OMP: Error #15". This setting lets the second copy load. It is Intel's
# documented workaround; the clean alternative is a fresh pip-only environment (README).
# setdefault: a value the user set themselves is never overwritten.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
