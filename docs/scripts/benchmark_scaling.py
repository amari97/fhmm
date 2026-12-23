"""Per-iteration cost of variational versus exact inference as the chains grow.

Run from the repository root: ``uv run python docs/scripts/benchmark_scaling.py``.
The data are simulated, so nothing needs to be downloaded.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "tests")
from test_model import build  # noqa: E402

from fhmm.convergence import RelativeDiff  # noqa: E402

print("chains  joint states  VI s/it  exact s/it   (K=3, 300 sequences x 10 steps)")
for n_chain in (1, 2, 3, 4, 5, 6):
    generator = build(n_chain, increments=1.0)
    data, _ = generator.sample([10] * 300, rng=np.random.default_rng(0))
    row = []
    for exact in (False, True):
        model = build(n_chain, seed=1, exact=exact)
        model.fit(data, monitor=RelativeDiff(0.0, 1))  # compile
        start = time.perf_counter()
        model.fit(data, monitor=RelativeDiff(0.0, 4))
        row.append((time.perf_counter() - start) / 4)
    print(f"{n_chain:6d}  {3**n_chain:12d}  {row[0]:7.2f}  {row[1]:10.2f}", flush=True)
