"""Put the repository root on the path, for ``fixtures``.

``fixtures`` holds the concrete reactor data the tests are written against
and is deliberately not part of the installed package, so it is imported
by path rather than as a dependency.
"""

import sys
from pathlib import Path

ROOT = str(Path(__file__).parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
