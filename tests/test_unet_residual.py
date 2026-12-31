import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, 'backend')
from app.services import inference

UNET_ROOT = Path(__file__).resolve().parents[1] / 'backend' / 'trained_models' / 'unet'


def _run_residual(score_map, category):
    with patch.object(inference.settings, 'unet_root', str(UNET_ROOT)):
        return inference.unet_residual_mask(score_map, category)


def test_residual_categories_include_toothbrush_and_wood():
    assert 'toothbrush' in inference.UNET_RESIDUAL_CATEGORIES
    assert 'wood' in inference.UNET_RESIDUAL_CATEGORIES


def test_reference_map_alone_is_not_flagged():
    for category in ('toothbrush', 'wood'):
        with patch.object(inference.settings, 'unet_root', str(UNET_ROOT)):
            template = inference._unet_normal_template(category)
        assert template is not None
        assert template.shape == (256, 256)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(f'UNET_RESIDUAL_THRESHOLD_{category.upper()}', None)
            mask, score, threshold, is_defect = _run_residual(template.copy(), category)
        assert not is_defect
        assert score is not None and score < threshold
        assert int(mask.sum()) == 0


def test_local_residual_above_threshold_is_flagged_and_localized():
    for category, threshold in (('toothbrush', 0.022), ('wood', 0.22)):
        with patch.object(inference.settings, 'unet_root', str(UNET_ROOT)):
            template = inference._unet_normal_template(category)
        score_map = template.copy()
        score_map[100:180, 100:180] += 0.5
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(f'UNET_RESIDUAL_THRESHOLD_{category.upper()}', None)
            mask, score, got_threshold, is_defect = _run_residual(score_map, category)
        assert abs(score - 0.5) < 1e-3
        assert abs(got_threshold - threshold) < 1e-9
        assert is_defect
        assert int(mask.sum()) > 0


def test_residual_threshold_env_override():
    with patch.object(inference.settings, 'unet_root', str(UNET_ROOT)):
        template = inference._unet_normal_template('toothbrush')
    score_map = template.copy()
    score_map[100:180, 100:180] += 0.5
    with patch.dict(os.environ, {'UNET_RESIDUAL_THRESHOLD_TOOTHBRUSH': '0.9'}):
        mask, score, threshold, is_defect = _run_residual(score_map, 'toothbrush')
    assert threshold == 0.9
    assert score < threshold
    assert not is_defect and int(mask.sum()) == 0
