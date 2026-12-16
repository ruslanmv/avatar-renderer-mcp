"""
tests/test_lipsync.py — compositing geometry of the in-process Wav2Lip renderer.

Pure-logic tests: no model weights, no GPU, no network.
"""
import pytest

from app import lipsync

RECT = (230, 138, 295, 295)   # Haar face rect (x, y, w, h) in a 768x768 portrait
SHAPE = (768, 768, 3)


def _silent(pattern):
    return [c == "s" for c in pattern]


# --------------------------------------------------------------------------- #
# Tight model crop
# --------------------------------------------------------------------------- #
def test_model_crop_is_tight_and_includes_the_chin():
    x, y, w, h = RECT
    x1, y1, x2, y2 = lipsync._model_crop_box(RECT, SHAPE)
    loose = lipsync._detect_face_box.__defaults__[0]  # the 25% report box padding

    assert y2 > y + h                      # extends below the face rect → chin inside
    assert x1 >= x and x2 <= x + w         # never wider than the face rect
    assert y1 >= y - int(h * 0.05)         # no forehead/hair padding
    crop_area = (x2 - x1) * (y2 - y1)
    loose_area = (w * (1 + 2 * loose)) * (h * (1 + 2 * loose))
    assert crop_area < 0.5 * loose_area    # the face fills the 96px model input


def test_model_crop_is_clipped_to_the_image():
    x1, y1, x2, y2 = lipsync._model_crop_box((0, 0, 100, 100), (100, 100, 3), pad=(0.5, 0.5, 0.5, 0.5))
    assert (x1, y1, x2, y2) == (0, 0, 100, 100)


# --------------------------------------------------------------------------- #
# Mouth-only, feathered blend mask
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def mask():
    pytest.importorskip("cv2")
    crop = lipsync._model_crop_box(RECT, SHAPE)
    return lipsync._mouth_blend_mask(SHAPE, RECT, crop)[..., 0], crop


def test_mask_keeps_everything_but_the_mouth_original(mask):
    m, _ = mask
    x, y, w, h = RECT
    assert m.min() >= 0.0 and m.max() <= 1.0
    # Eyes / glasses / forehead: the upper half of the face is untouched.
    assert m[y:y + int(h * 0.45), :].max() == 0.0
    # The mouth itself is 100% generated (no source mouth showing through).
    assert m[y + int(h * 0.77), x + int(w * 0.50)] == 1.0
    assert m[y + int(h * 0.70):y + int(h * 0.92), x + int(w * 0.32):x + int(w * 0.68)].min() == 1.0


def test_mask_is_zero_on_and_outside_the_crop_border(mask):
    m, (x1, y1, x2, y2) = mask
    outside = m.copy()
    outside[y1:y2, x1:x2] = 0.0
    assert outside.max() == 0.0
    # Exactly zero on the border itself → no rectangular seam, no line across the chin.
    assert m[y1, x1:x2].max() == 0.0 and m[y2 - 1, x1:x2].max() == 0.0
    assert m[y1:y2, x1].max() == 0.0 and m[y1:y2, x2 - 1].max() == 0.0


def test_mask_is_feathered_not_a_hard_edge(mask):
    m, (x1, y1, x2, y2) = mask
    import numpy as np

    # Largest step between neighbouring pixels: a hard-edged mask would give 1.0.
    assert float(np.abs(np.diff(m, axis=0)).max()) < 0.1
    assert float(np.abs(np.diff(m, axis=1)).max()) < 0.1


def test_mask_stays_zero_at_the_border_when_the_face_touches_the_image_edge():
    pytest.importorskip("cv2")
    rect = (0, 40, 200, 200)                      # face cut by the left/bottom image edge
    shape = (230, 300, 3)
    crop = lipsync._model_crop_box(rect, shape)
    m = lipsync._mouth_blend_mask(shape, rect, crop)[..., 0]
    x1, y1, x2, y2 = crop
    assert m[y2 - 1, x1:x2].max() == 0.0 and m[y1:y2, x1].max() == 0.0
    assert m.max() > 0.9                          # the mouth is still blended


# --------------------------------------------------------------------------- #
# Speech gate
# --------------------------------------------------------------------------- #
def test_gate_treats_a_short_dip_inside_speech_as_speech():
    assert lipsync._speech_gate(_silent("...s...ss....sss...")) == [1.0] * 19


def test_gate_ramps_into_and_out_of_a_real_pause():
    gate = lipsync._speech_gate(_silent("...ssssssss..."))
    assert gate[:3] == [1.0] * 3 and gate[-3:] == [1.0] * 3
    pause = gate[3:11]
    assert pause[0] == pytest.approx(2 / 3) and pause[1] == pytest.approx(1 / 3)
    assert pause[2:6] == [0.0] * 4                # the resting face in the middle
    assert pause[6] == pytest.approx(1 / 3) and pause[7] == pytest.approx(2 / 3)
    # No frame-to-frame jump larger than one ramp step.
    assert max(abs(a - b) for a, b in zip(gate, gate[1:])) <= 1 / 3 + 1e-9


def test_gate_edge_cases():
    assert lipsync._speech_gate([]) == []
    assert lipsync._speech_gate(_silent("ssss")) == [0.0] * 4      # nothing spoken
    assert lipsync._speech_gate(_silent("....")) == [1.0] * 4
    # A short silent lead-in/out is a real pause (not filled), only ramped.
    assert lipsync._speech_gate(_silent("ss....ss"))[0] == pytest.approx(1 / 3)
