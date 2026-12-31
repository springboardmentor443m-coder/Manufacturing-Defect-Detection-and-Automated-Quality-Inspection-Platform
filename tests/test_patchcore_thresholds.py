import os
import sys
from unittest.mock import patch

sys.path.insert(0, 'backend')
import numpy as np
from app.services.inference import patchcore_category_threshold, patchcore_mask


def test_metal_nut_normal_score_is_not_flagged():
    # 28.5 is the typical top-1% interior score for a normal metal_nut image.
    # The global 26.8 cutoff used to mark these as defective.
    score_map = np.full((64, 64), 28.5, dtype=np.float32)
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('PATCHCORE_THRESHOLD_METAL_NUT', None)
        mask, top_mean, threshold, is_defect = patchcore_mask(score_map, 'metal_nut')
    assert threshold >= 29.2
    assert abs(top_mean - 28.5) < 0.05
    assert not is_defect
    assert int(mask.sum()) == 0


def test_metal_nut_defect_above_threshold_is_localized():
    score_map = np.full((64, 64), 28.0, dtype=np.float32)
    score_map[20:44, 20:44] = 30.5
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('PATCHCORE_THRESHOLD_METAL_NUT', None)
        mask, top_mean, threshold, is_defect = patchcore_mask(score_map, 'metal_nut')
    assert threshold >= 29.2
    assert is_defect
    assert mask.any()


def test_patchcore_threshold_env_override():
    score_map = np.full((64, 64), 28.5, dtype=np.float32)
    with patch.dict(os.environ, {'PATCHCORE_THRESHOLD_METAL_NUT': '28.0'}):
        mask, top_mean, threshold, is_defect = patchcore_mask(score_map, 'metal_nut')
    assert threshold == 28.0
    assert is_defect


def test_other_categories_keep_default_threshold():
    assert patchcore_category_threshold('bottle') == 26.8
    assert patchcore_category_threshold('metal_nut') >= 29.2
    assert patchcore_category_threshold('metal_nut', threshold=30.0) == 30.0


def test_wood_threshold_calibrated_from_normals():
    # 19 normal wood images score 15.73-21.52; the global 26.8 cutoff missed
    # most defective wood images. Normal wood images must still pass.
    assert patchcore_category_threshold('wood') == 22.0
    normal_map = np.full((64, 64), 21.0, dtype=np.float32)
    defect_map = np.full((64, 64), 20.0, dtype=np.float32)
    defect_map[20:44, 20:44] = 23.5
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('PATCHCORE_THRESHOLD_WOOD', None)
        mask, _, threshold, is_defect = patchcore_mask(normal_map, 'wood')
        assert threshold == 22.0
        assert not is_defect and int(mask.sum()) == 0
        mask, top_mean, _, is_defect = patchcore_mask(defect_map, 'wood')
        assert top_mean >= 22.0
        assert is_defect and mask.any()
