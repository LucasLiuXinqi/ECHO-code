"""Exercise real marker detection on both OpenCV even-row board conventions."""
import importlib.util
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "CharucoDetector"):
    pytest.skip("requires OpenCV ChArUco detector", allow_module_level=True)

spec = importlib.util.spec_from_file_location(
    "check_charuco_board", Path(__file__).resolve().parents[1] / "calibration/check_charuco_board.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


@pytest.mark.parametrize("legacy", [False, True])
def test_detects_all_printed_corners_using_dictionary_superset(legacy):
    # Render using the smaller dictionary to test detection via DICT_5X5_1000.
    source = cv2.aruco.CharucoBoard((9, 12), .03, .022,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    source.setLegacyPattern(legacy)
    image = source.generateImage((1000, 1300), marginSize=50)
    board = checker.make_board(9, 12, .03, .022, legacy)
    _, ids, _, markers = checker.detect(image, board)
    assert set(ids.ravel()) == set(range(88))
    assert set(markers.ravel()) == set(range(54))
