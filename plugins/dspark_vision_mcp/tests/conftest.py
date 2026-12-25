"""Pytest bootstrap for the ds4f-vision plugin.

install_harnesses.py lives at the plugin root as a standalone script (not a
package), so tests import it via sys.path. The dspark_vision_mcp package is
instead imported from the installed build, so we insert the plugin root AFTER
checking — plugin-root insertion only adds install_harnesses which isn't
otherwise importable.
"""

from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
