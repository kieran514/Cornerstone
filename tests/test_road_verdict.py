"""When a new route may replace the old one."""
import sys
from pathlib import Path
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "tools")]
try: from road_test import better
except FileNotFoundError: pytest.skip("no dashcam folder on this computer", allow_module_level=True)


@pytest.mark.parametrize("a,b,say", [((2.5, 9, 69), (2.5, 0, 30), True), ((2.5, 0, 14), (2.5, 0, 5), False), ((2.5, 9, 14), (2.5, 0, 40), False), ((2.5, 0, None), (2.7, 0, None), True), ((2.5, 9, 14), (2.3, 0, 14), False), ((0.4, 14, None), (0.9, 0, None), False), ((2.5, 0, 14), (2.8, 4, 14), False)])
def test_verdict(a, b, say): assert better(a, b) is say
