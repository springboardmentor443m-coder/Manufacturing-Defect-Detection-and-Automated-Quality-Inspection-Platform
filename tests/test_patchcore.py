"""Unit tests for VisionInspect AI - Modular PatchCore Package.

Tests component contracts for:
1. PatchCoreFeatureExtractor (shape validation, parameter freezing, weight governance).
2. PatchMemoryBank (category isolation, finite checking, serialization, metadata).
3. GreedyKCenterSampler (coreset reduction, determinism, input validation).

NOTE: All tests utilize synthetic tensors to strictly test component contracts and boundary
conditions. They do not claim ImageNet pretrained model validation.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from src.models.patchcore import (
    APPROVED_CATEGORIES,
    AnomalyScoreResult,
    BaseCoresetSampler,
    CategoryMismatchError,
    CoresetResult,
    EmptyMemoryBankError,
    EmptyTrainingDataError,
    FeatureExtractionOutput,
    GreedyKCenterSampler,
    InvalidCategoryError,
    InvalidFeatureMatrixError,
    InvalidInputTensorError,
    InvalidMemoryBankDataError,
    InvalidMemoryBankFileError,
    InvalidModelArtifactError,
    InvalidSamplingParameterError,
    InvalidTrainingDataError,
    ModelNotFittedError,
    PatchCoreEvaluationResult,
    PatchCoreFeatureExtractor,
    PatchCoreModel,
    PatchCoreModelError,
    PatchCorePrediction,
    PatchCoreScorer,
    PatchCoreScorerError,
    PatchMemoryBank,
    PretrainedWeightsUnavailableError,
    ScorerDimensionMismatchError,
    ScorerInvalidInputError,
    WeightStatus,
    # Evaluation Pipeline exports
    AggregateEvaluationReport,
    CategoryEvaluationResult,
    EvaluationError,
    InvalidEvaluationDataError,
    MetricComputationError,
    PatchCoreEvaluator,
    compute_aupro,
    compute_image_auroc,
    compute_pixel_ap,
    compute_pixel_auroc,
    # Calibration & Decision Policy exports
    CalibrationConfig,
    CalibrationError,
    CalibrationResult,
    CategoryThreshold,
    InspectionDecision,
    InvalidCalibrationDataError,
    InvalidThresholdError,
    PatchCoreDecisionPolicy,
    PatchCoreThresholdCalibrator,
    # Unified Inspection Service exports
    ArtifactIntegrityError,
    InspectionServiceError,
    PatchCoreInspectionResult,
    PatchCoreInspectionService,
    ServiceNotReadyError,
)


# =====================================================================
# 1. PatchCoreFeatureExtractor Tests
# =====================================================================

class TestPatchCoreFeatureExtractor:
    """Tests for PatchCoreFeatureExtractor."""

    def test_structural_initialization_defaults(self) -> None:
        """Verifies structural initialization when pretrained=False."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)

        assert not extractor.is_pretrained
        assert extractor.weight_status == WeightStatus.STRUCTURAL_UNINITIALIZED
        assert extractor.feature_dim == 384
        assert not extractor.training, "Extractor must be in eval() mode"

        # Verify all parameters are completely frozen (zero gradients)
        total_params = sum(p.numel() for p in extractor.parameters())
        trainable_params = sum(p.numel() for p in extractor.parameters() if p.requires_grad)
        assert total_params > 0
        assert trainable_params == 0, "All parameters must have requires_grad=False"

    def test_missing_pretrained_checkpoint_raises_error(self) -> None:
        """Verifies requesting pretrained=True without cached weights raises PretrainedWeightsUnavailableError."""
        # Target a non-existent checkpoint path
        non_existent_path = Path("non/existent/path/resnet18-f37072fd.pth")

        with pytest.raises(PretrainedWeightsUnavailableError) as exc_info:
            PatchCoreFeatureExtractor(pretrained=True, checkpoint_path=non_existent_path)

        assert "unavailable" in str(exc_info.value).lower()
        assert "network downloads are restricted" in str(exc_info.value).lower()

    def test_authorized_pretrained_checkpoint_loading(self) -> None:
        """Verifies loading the authorized cached pretrained ResNet18 checkpoint."""
        extractor = PatchCoreFeatureExtractor(pretrained=True)

        assert extractor.is_pretrained is True
        assert extractor.weight_status == WeightStatus.PRETRAINED_CACHED
        assert extractor.feature_dim == 384
        assert not extractor.training

        total_params = sum(p.numel() for p in extractor.parameters())
        trainable_params = sum(p.numel() for p in extractor.parameters() if p.requires_grad)
        assert total_params == 2_782_784
        assert trainable_params == 0

        # Verify forward pass on synthetic input
        dummy_input = torch.randn(1, 3, 256, 256)
        out = extractor.forward_detailed(dummy_input)
        assert out.patches.shape == (1, 1024, 384)
        assert torch.isfinite(out.patches).all()


    def test_forward_output_shapes_single_image(self) -> None:
        """Verifies tensor shapes for a single image input (B=1, 3, 256, 256)."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        dummy_input = torch.randn(1, 3, 256, 256, dtype=torch.float32)

        # 1. Forward detailed
        output = extractor.forward_detailed(dummy_input)
        assert isinstance(output, FeatureExtractionOutput)
        assert output.layer2_features.shape == (1, 128, 32, 32)
        assert output.layer3_features.shape == (1, 256, 16, 16)
        assert output.layer3_upsampled.shape == (1, 256, 32, 32)
        assert output.feature_map.shape == (1, 384, 32, 32)
        assert output.patches.shape == (1, 1024, 384)
        assert output.spatial_resolution == (32, 32)
        assert output.feature_dim == 384

        # 2. Standard forward
        patches = extractor(dummy_input)
        assert patches.shape == (1, 1024, 384)

    def test_forward_output_shapes_batch(self) -> None:
        """Verifies tensor shapes for a batch input (B=4, 3, 256, 256)."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        dummy_batch = torch.randn(4, 3, 256, 256, dtype=torch.float32)

        patches = extractor(dummy_batch)
        assert patches.shape == (4, 1024, 384)

    def test_input_validation_invalid_type(self) -> None:
        """Rejects non-tensor input."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        with pytest.raises(InvalidInputTensorError, match="Expected torch.Tensor"):
            extractor(None)  # type: ignore

    def test_input_validation_invalid_dimensions(self) -> None:
        """Rejects non-4D input tensors."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        with pytest.raises(InvalidInputTensorError, match="Expected 4D input tensor"):
            extractor(torch.randn(3, 256, 256))

    def test_input_validation_invalid_channels(self) -> None:
        """Rejects non-RGB (e.g. 1-channel or 4-channel) input tensors."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        with pytest.raises(InvalidInputTensorError, match="Expected 3 input channels"):
            extractor(torch.randn(1, 1, 256, 256))

    def test_input_validation_invalid_dtype(self) -> None:
        """Rejects non-floating point input tensors."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        int_tensor = torch.randint(0, 255, (1, 3, 256, 256), dtype=torch.uint8)
        with pytest.raises(InvalidInputTensorError, match="floating-point"):
            extractor(int_tensor)

    def test_input_validation_nan_and_inf(self) -> None:
        """Rejects tensors containing NaN or Inf."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)

        nan_tensor = torch.randn(1, 3, 256, 256)
        nan_tensor[0, 0, 10, 10] = float("nan")
        with pytest.raises(InvalidInputTensorError, match="NaN"):
            extractor(nan_tensor)

        inf_tensor = torch.randn(1, 3, 256, 256)
        inf_tensor[0, 0, 10, 10] = float("inf")
        with pytest.raises(InvalidInputTensorError, match="infinite"):
            extractor(inf_tensor)

    def test_feature_extractor_determinism(self) -> None:
        """Verifies repeated inference on identical inputs produces identical tensors."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        dummy_input = torch.randn(1, 3, 256, 256)

        out1 = extractor(dummy_input)
        out2 = extractor(dummy_input)

        max_diff = torch.max(torch.abs(out1 - out2)).item()
        assert max_diff == 0.0, "Feature extractor must be strictly deterministic"


# =====================================================================
# 2. PatchMemoryBank Tests
# =====================================================================

class TestPatchMemoryBank:
    """Tests for PatchMemoryBank."""

    def test_initialization_valid_categories(self) -> None:
        """Verifies valid initialization across target categories."""
        for cat in ["bottle", "metal_nut", "tile"]:
            bank = PatchMemoryBank(category=cat)
            assert bank.category == cat
            assert bank.feature_dim == 384
            assert bank.is_empty
            assert len(bank) == 0

    def test_initialization_invalid_category(self) -> None:
        """Rejects empty or non-string category names."""
        with pytest.raises(ValueError, match="non-empty string"):
            PatchMemoryBank(category="")
        with pytest.raises(ValueError, match="non-empty string"):
            PatchMemoryBank(category="   ")

    def test_initialization_invalid_feature_dim(self) -> None:
        """Rejects non-positive feature dimensions."""
        with pytest.raises(ValueError, match="positive"):
            PatchMemoryBank(category="bottle", feature_dim=0)

    def test_empty_memory_bank_access_rejection(self) -> None:
        """Accessing embeddings on an empty bank raises EmptyMemoryBankError."""
        bank = PatchMemoryBank(category="bottle")
        with pytest.raises(EmptyMemoryBankError, match="is empty"):
            _ = bank.embeddings

    def test_add_2d_and_3d_embeddings(self) -> None:
        """Verifies adding both 2D (N, D) and 3D (B, P, D) embeddings."""
        bank = PatchMemoryBank(category="bottle")

        # 1. Add 2D tensor (10, 384)
        emb_2d = torch.randn(10, 384, dtype=torch.float32)
        total = bank.add(emb_2d, category="bottle")
        assert total == 10
        assert len(bank) == 10
        assert not bank.is_empty
        assert bank.embeddings.shape == (10, 384)

        # 2. Add 3D tensor (2, 5, 384) -> 10 patches
        emb_3d = torch.randn(2, 5, 384, dtype=torch.float32)
        total = bank.add(emb_3d, category="bottle")
        assert total == 20
        assert len(bank) == 20
        assert bank.embeddings.shape == (20, 384)

    def test_dimension_mismatch_rejection(self) -> None:
        """Rejects embeddings with wrong feature dimension."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        invalid_dim_tensor = torch.randn(10, 128, dtype=torch.float32)

        with pytest.raises(InvalidMemoryBankDataError, match="Feature dimension mismatch"):
            bank.add(invalid_dim_tensor, category="bottle")

    def test_empty_tensor_rejection(self) -> None:
        """Rejects empty embedding tensors."""
        bank = PatchMemoryBank(category="bottle")
        empty_tensor = torch.empty(0, 384, dtype=torch.float32)

        with pytest.raises(InvalidMemoryBankDataError, match="empty tensor"):
            bank.add(empty_tensor, category="bottle")

    def test_nan_and_inf_rejection(self) -> None:
        """Rejects embeddings containing NaN or Inf."""
        bank = PatchMemoryBank(category="bottle")

        nan_emb = torch.randn(5, 384)
        nan_emb[2, 50] = float("nan")
        with pytest.raises(InvalidMemoryBankDataError, match="NaN"):
            bank.add(nan_emb, category="bottle")

        inf_emb = torch.randn(5, 384)
        inf_emb[1, 100] = float("inf")
        with pytest.raises(InvalidMemoryBankDataError, match="infinite"):
            bank.add(inf_emb, category="bottle")

    def test_category_mismatch_rejection_on_add(self) -> None:
        """Strictly prevents adding embeddings of a different category."""
        bank = PatchMemoryBank(category="bottle")
        metal_nut_emb = torch.randn(10, 384)

        with pytest.raises(CategoryMismatchError, match="Category mismatch"):
            bank.add(metal_nut_emb, category="metal_nut")

    def test_merge_category_isolation(self) -> None:
        """Merges memory banks with identical category, rejects different categories."""
        bank_bottle_1 = PatchMemoryBank(category="bottle")
        bank_bottle_1.add(torch.randn(10, 384), category="bottle")

        bank_bottle_2 = PatchMemoryBank(category="bottle")
        bank_bottle_2.add(torch.randn(15, 384), category="bottle")

        bank_tile = PatchMemoryBank(category="tile")
        bank_tile.add(torch.randn(20, 384), category="tile")

        # 1. Valid merge (same category)
        total = bank_bottle_1.merge(bank_bottle_2)
        assert total == 25
        assert len(bank_bottle_1) == 25

        # 2. Invalid merge (cross-category)
        with pytest.raises(CategoryMismatchError, match="Cannot merge memory bank"):
            bank_bottle_1.merge(bank_tile)

    def test_independent_category_isolation(self) -> None:
        """Verifies complete state isolation between bottle, metal_nut, and tile banks."""
        b_bank = PatchMemoryBank(category="bottle")
        m_bank = PatchMemoryBank(category="metal_nut")
        t_bank = PatchMemoryBank(category="tile")

        b_bank.add(torch.ones(10, 384) * 1.0, category="bottle")
        m_bank.add(torch.ones(20, 384) * 2.0, category="metal_nut")
        t_bank.add(torch.ones(30, 384) * 3.0, category="tile")

        assert len(b_bank) == 10
        assert len(m_bank) == 20
        assert len(t_bank) == 30

        # Clearing one bank does not affect the others
        b_bank.clear()
        assert b_bank.is_empty
        assert len(m_bank) == 20
        assert len(t_bank) == 30

    def test_serialization_and_loading(self) -> None:
        """Verifies atomic save and load with verified metadata roundtrip."""
        bank = PatchMemoryBank(category="metal_nut")
        sample_emb = torch.randn(50, 384)
        bank.add(sample_emb, category="metal_nut")

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "metal_nut_bank.pt"
            saved_file = bank.save(save_path)
            assert saved_file.is_file()

            # 1. Successful Load
            loaded_bank = PatchMemoryBank.load(saved_file, expected_category="metal_nut")
            assert loaded_bank.category == "metal_nut"
            assert len(loaded_bank) == 50
            assert torch.allclose(loaded_bank.embeddings, sample_emb)

            # 2. Load with mismatched expected category
            with pytest.raises(CategoryMismatchError, match="Category mismatch on load"):
                PatchMemoryBank.load(saved_file, expected_category="bottle")

    def test_save_empty_memory_bank_rejection(self) -> None:
        """Saving an empty memory bank raises EmptyMemoryBankError."""
        bank = PatchMemoryBank(category="tile")
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(EmptyMemoryBankError, match="Cannot save empty"):
                bank.save(Path(tmpdir) / "empty.pt")

    def test_external_mutation_protection(self) -> None:
        """Verifies that in-place mutation of returned .embeddings does not corrupt bank state."""
        bank = PatchMemoryBank(category="bottle")
        original_tensor = torch.randn(20, 384)
        bank.add(original_tensor, category="bottle")

        # 1. External modification of .embeddings property
        external_view = bank.embeddings
        external_view[0, 0] = 9999.0
        external_view.zero_()

        # Verify internal state is strictly unmodified
        internal_uncloned = bank.get_embeddings(clone=False)
        assert not torch.allclose(internal_uncloned, external_view), "Internal state was mutated!"
        assert torch.allclose(internal_uncloned, original_tensor), "Internal tensor values drifted!"
        assert bank.embeddings[0, 0] != 9999.0

    def test_internal_embeddings_access_and_cloning(self) -> None:
        """Verifies clone=False provides direct reference while clone=True creates distinct memory."""
        bank = PatchMemoryBank(category="tile")
        bank.add(torch.randn(10, 384), category="tile")

        ref = bank.get_embeddings(clone=False)
        cloned = bank.get_embeddings(clone=True)

        assert ref.data_ptr() == bank._embeddings.data_ptr(), "clone=False must share storage pointer"
        assert cloned.data_ptr() != bank._embeddings.data_ptr(), "clone=True must allocate distinct storage pointer"

    def test_metadata_immutability(self) -> None:
        """Verifies that mutating extra_info in returned metadata does not mutate bank state."""
        bank = PatchMemoryBank(category="bottle")
        bank.add(torch.randn(5, 384), category="bottle")
        bank._metadata_extra["nested"] = {"key": "val"}

        meta1 = bank.get_metadata()
        meta1.extra_info["nested"]["key"] = "HACKED"

        meta2 = bank.get_metadata()
        assert meta2.extra_info["nested"]["key"] == "val", "Internal metadata dictionary was corrupted!"

    def test_secure_deserialization_blocks_unsafe_classes(self) -> None:
        """Verifies weights_only=True blocks execution of arbitrary pickled classes or functions."""
        class MaliciousPayload:
            def __reduce__(self):
                import os
                return (os.system, ("echo EXPLOIT",))

        with tempfile.TemporaryDirectory() as tmpdir:
            unsafe_path = Path(tmpdir) / "unsafe_bank.pt"
            with open(unsafe_path, "wb") as f:
                import pickle
                pickle.dump({"metadata": {}, "embeddings": MaliciousPayload()}, f)

            with pytest.raises(InvalidMemoryBankFileError, match="Failed to securely load"):
                PatchMemoryBank.load(unsafe_path)

    def test_loading_truncated_or_corrupted_file(self) -> None:
        """Verifies loading a truncated or non-pickle file raises InvalidMemoryBankFileError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            corrupted_path = Path(tmpdir) / "corrupted.pt"
            with open(corrupted_path, "wb") as f:
                f.write(b"NOT_A_VALID_PYTORCH_FILE_HEADER_DATA_12345")

            with pytest.raises(InvalidMemoryBankFileError, match="Failed to securely load"):
                PatchMemoryBank.load(corrupted_path)

    def test_loading_corrupted_metadata_structure(self) -> None:
        """Verifies rejection of files with invalid metadata types or missing required fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Missing required key ('num_patches')
            bad_meta_path = Path(tmpdir) / "bad_meta.pt"
            torch.save(
                {"metadata": {"category": "bottle", "feature_dim": 384}, "embeddings": torch.randn(10, 384)},
                bad_meta_path,
            )
            with pytest.raises(InvalidMemoryBankFileError, match="Missing required metadata fields"):
                PatchMemoryBank.load(bad_meta_path)

            # 2. metadata is not a dictionary
            non_dict_meta = Path(tmpdir) / "non_dict_meta.pt"
            torch.save({"metadata": ["invalid", "list"], "embeddings": torch.randn(10, 384)}, non_dict_meta)
            with pytest.raises(InvalidMemoryBankFileError, match="Corrupted metadata"):
                PatchMemoryBank.load(non_dict_meta)

    def test_loading_tensor_integrity_failures(self) -> None:
        """Verifies rejection of files with shape mismatch, non-float type, or NaN/Inf values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = {
                "category": "bottle",
                "feature_dim": 384,
                "num_patches": 10,
                "created_at_utc": "2026-11-27T00:00:00Z",
                "schema_version": "1.0.0",
                "extra_info": {},
            }

            # 1. Shape mismatch (declared 10, actual 5)
            shape_mismatch_path = Path(tmpdir) / "shape_mismatch.pt"
            torch.save({"metadata": meta, "embeddings": torch.randn(5, 384)}, shape_mismatch_path)
            with pytest.raises(InvalidMemoryBankFileError, match="Corrupted embeddings shape"):
                PatchMemoryBank.load(shape_mismatch_path)

            # 2. Non-floating-point tensor (int64)
            int_tensor_path = Path(tmpdir) / "int_tensor.pt"
            torch.save(
                {"metadata": meta, "embeddings": torch.ones(10, 384, dtype=torch.int64)},
                int_tensor_path,
            )
            with pytest.raises(InvalidMemoryBankFileError, match="expected floating-point tensor"):
                PatchMemoryBank.load(int_tensor_path)

            # 3. Tensor containing NaN
            nan_path = Path(tmpdir) / "nan_tensor.pt"
            nan_emb = torch.randn(10, 384)
            nan_emb[0, 0] = float("nan")
            torch.save({"metadata": meta, "embeddings": nan_emb}, nan_path)
            with pytest.raises(InvalidMemoryBankFileError, match="contains NaN values"):
                PatchMemoryBank.load(nan_path)

            # 4. Tensor containing Inf
            inf_path = Path(tmpdir) / "inf_tensor.pt"
            inf_emb = torch.randn(10, 384)
            inf_emb[0, 0] = float("inf")
            torch.save({"metadata": meta, "embeddings": inf_emb}, inf_path)
            with pytest.raises(InvalidMemoryBankFileError, match="contains infinite"):
                PatchMemoryBank.load(inf_path)


# =====================================================================
# 3. GreedyKCenterSampler Tests
# =====================================================================

class TestGreedyKCenterSampler:
    """Tests for GreedyKCenterSampler."""

    def test_sampling_ratio_validation(self) -> None:
        """Rejects invalid sampling ratios outside (0.0, 1.0]."""
        with pytest.raises(InvalidSamplingParameterError):
            GreedyKCenterSampler(sampling_ratio=0.0)
        with pytest.raises(InvalidSamplingParameterError):
            GreedyKCenterSampler(sampling_ratio=-0.1)
        with pytest.raises(InvalidSamplingParameterError):
            GreedyKCenterSampler(sampling_ratio=1.5)

    def test_coreset_output_shape_preservation(self) -> None:
        """Verifies coreset selection preserves dimension and targets sample count."""
        sampler = GreedyKCenterSampler(sampling_ratio=0.10, random_state=42)
        features = torch.randn(100, 384, dtype=torch.float32)

        result = sampler.sample(features)
        assert isinstance(result, CoresetResult)
        assert result.coreset_features.shape == (10, 384)
        assert result.selected_indices.shape == (10,)
        assert result.source_patches == 100
        assert result.coreset_patches == 10
        assert result.sampling_ratio == 0.10

    def test_coreset_n_samples_explicit(self) -> None:
        """Verifies explicit n_samples override."""
        sampler = GreedyKCenterSampler(sampling_ratio=0.50, random_state=42)
        features = torch.randn(80, 384)

        result = sampler.sample(features, n_samples=15)
        assert result.coreset_features.shape == (15, 384)
        assert result.coreset_patches == 15

    def test_coreset_target_k_greater_than_n(self) -> None:
        """When k >= N, returns all original features."""
        sampler = GreedyKCenterSampler(sampling_ratio=1.0)
        features = torch.randn(25, 384)

        result = sampler.sample(features, n_samples=50)
        assert result.coreset_patches == 25
        assert torch.allclose(result.coreset_features, features)

    def test_coreset_determinism(self) -> None:
        """Verifies identical seed yields exact identical selected indices and features."""
        features = torch.randn(150, 384)

        sampler1 = GreedyKCenterSampler(sampling_ratio=0.20, random_state=123)
        sampler2 = GreedyKCenterSampler(sampling_ratio=0.20, random_state=123)

        res1 = sampler1.sample(features)
        res2 = sampler2.sample(features)

        assert torch.equal(res1.selected_indices, res2.selected_indices)
        assert torch.equal(res1.coreset_features, res2.coreset_features)

    def test_invalid_feature_matrix_rejection(self) -> None:
        """Rejects non-2D, empty, or non-finite feature matrices."""
        sampler = GreedyKCenterSampler(sampling_ratio=0.10)

        with pytest.raises(InvalidFeatureMatrixError, match="Expected torch.Tensor"):
            sampler.sample([[1.0, 2.0]])  # type: ignore

        with pytest.raises(InvalidFeatureMatrixError, match="must be 2D"):
            sampler.sample(torch.randn(10, 10, 384))

        with pytest.raises(InvalidFeatureMatrixError, match="cannot have zero"):
            sampler.sample(torch.empty(0, 384))

        nan_features = torch.randn(20, 384)
        nan_features[5, 10] = float("nan")
        with pytest.raises(InvalidFeatureMatrixError, match="NaN"):
            sampler.sample(nan_features)

    def test_sample_memory_bank_integration(self) -> None:
        """Verifies sampling a PatchMemoryBank returns a new category-isolated bank."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        raw_emb = torch.randn(200, 384)
        bank.add(raw_emb, category="bottle")

        sampler = GreedyKCenterSampler(sampling_ratio=0.05, random_state=99)
        coreset_bank = sampler.sample_memory_bank(bank)

        assert isinstance(coreset_bank, PatchMemoryBank)
        assert coreset_bank.category == "bottle"
        assert len(coreset_bank) == 10
        assert coreset_bank.feature_dim == 384

        # Check provenance metadata
        meta = coreset_bank.get_metadata()
        assert meta.extra_info.get("is_coreset") is True
        assert meta.extra_info.get("source_patches") == 200
        assert meta.extra_info.get("coreset_patches") == 10
        assert meta.extra_info.get("sampler") == "GreedyKCenterSampler"


# =====================================================================
# 4. PatchCoreScorer Tests
# =====================================================================

class TestPatchCoreScorer:
    """Tests for PatchCoreScorer component contracts, distance correctness, and anomaly map generation."""

    def test_scorer_initialization_defaults(self) -> None:
        """Verifies default initialization properties."""
        scorer = PatchCoreScorer()

        assert scorer.feature_dim == 384
        assert scorer.spatial_resolution == (32, 32)
        assert scorer.num_patches == 1024
        assert scorer.target_size == (256, 256)
        assert scorer.chunk_size == 256
        assert scorer.scoring_strategy == "max"
        assert scorer.top_percentile == 0.05
        assert scorer.device == torch.device("cpu")

    def test_scorer_parameter_validation(self) -> None:
        """Verifies parameter validation on construction."""
        with pytest.raises(ValueError, match="feature_dim must be positive"):
            PatchCoreScorer(feature_dim=0)

        with pytest.raises(ValueError, match="spatial_resolution"):
            PatchCoreScorer(spatial_resolution=(0, 32))

        with pytest.raises(ValueError, match="target_size"):
            PatchCoreScorer(target_size=(256, -1))

        with pytest.raises(ValueError, match="chunk_size must be positive"):
            PatchCoreScorer(chunk_size=-10)

        with pytest.raises(ValueError, match="Unsupported scoring_strategy"):
            PatchCoreScorer(scoring_strategy="unknown_strategy")

        with pytest.raises(ValueError, match="top_percentile"):
            PatchCoreScorer(top_percentile=0.0)

        with pytest.raises(ValueError, match="top_percentile"):
            PatchCoreScorer(top_percentile=1.5)

    def test_exact_nearest_neighbor_distance(self) -> None:
        """Verifies exact Euclidean distance computation against known synthetic points."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        # 3 center points in R^384
        c1 = torch.zeros(384)
        c2 = torch.zeros(384)
        c2[0] = 10.0
        c3 = torch.zeros(384)
        c3[0] = 20.0
        bank.add(torch.stack([c1, c2, c3]), category="bottle")

        scorer = PatchCoreScorer(feature_dim=384, spatial_resolution=(2, 2), target_size=(4, 4))

        # Query points with known distance:
        # q0: at distance 3.0 from c1 -> [3.0, 0, ...]
        q0 = torch.zeros(384)
        q0[0] = 3.0
        # q1: at distance 4.0 from c2 -> [14.0, 0, ...]
        q1 = torch.zeros(384)
        q1[0] = 14.0
        # q2: exactly c3 -> distance 0.0
        q2 = c3.clone()
        # q3: at distance 5.0 from c1 -> [0, 5.0, 0, ...]
        q3 = torch.zeros(384)
        q3[1] = 5.0

        query = torch.stack([q0, q1, q2, q3]).unsqueeze(0)  # Shape (1, 4, 384)
        result = scorer.score(query, bank, expected_category="bottle")

        expected_dists = torch.tensor([[3.0, 4.0, 0.0, 5.0]])
        assert torch.allclose(result.patch_scores, expected_dists, atol=1e-5)
        assert pytest.approx(result.image_scores.item(), abs=1e-5) == 5.0

    def test_chunked_vs_unchunked_numerical_equivalence(self) -> None:
        """Verifies chunked nearest-neighbor calculation is numerically identical to unchunked."""
        torch.manual_seed(42)
        bank = PatchMemoryBank(category="metal_nut", feature_dim=384)
        nominal_patches = torch.randn(200, 384)
        bank.add(nominal_patches, category="metal_nut")

        query = torch.randn(2, 1024, 384)

        # Scorer with chunk_size=16 (chunked)
        scorer_chunked = PatchCoreScorer(chunk_size=16)
        res_chunked = scorer_chunked.score(query, bank)

        # Scorer with chunk_size=4096 (unchunked, larger than B*P=2048)
        scorer_unchunked = PatchCoreScorer(chunk_size=4096)
        res_unchunked = scorer_unchunked.score(query, bank)

        assert torch.allclose(res_chunked.patch_scores, res_unchunked.patch_scores, atol=1e-5)
        assert torch.allclose(res_chunked.image_scores, res_unchunked.image_scores, atol=1e-5)
        assert torch.allclose(res_chunked.anomaly_map, res_unchunked.anomaly_map, atol=1e-5)

    def test_anomaly_map_shape_and_upsampling(self) -> None:
        """Verifies anomaly map is bilinearly upsampled to target_size (B, 1, H, W)."""
        bank = PatchMemoryBank(category="tile", feature_dim=384)
        bank.add(torch.randn(50, 384), category="tile")

        scorer = PatchCoreScorer(
            feature_dim=384,
            spatial_resolution=(32, 32),
            target_size=(256, 256),
        )
        query = torch.randn(1, 1024, 384)
        result = scorer.score(query, bank)

        assert isinstance(result, AnomalyScoreResult)
        assert result.anomaly_map.shape == (1, 1, 256, 256)
        assert result.patch_scores.shape == (1, 1024)
        assert result.image_scores.shape == (1,)
        assert (result.anomaly_map >= 0.0).all(), "Anomaly distances must be non-negative"

    def test_batch_query_evaluation(self) -> None:
        """Verifies scoring multiple images in a batch matches scoring them independently."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        bank.add(torch.randn(80, 384), category="bottle")

        scorer = PatchCoreScorer()
        b1 = torch.randn(1, 1024, 384)
        b2 = torch.randn(1, 1024, 384)
        batch = torch.cat([b1, b2], dim=0)  # Shape (2, 1024, 384)

        res_batch = scorer.score(batch, bank)
        res_b1 = scorer.score(b1, bank)
        res_b2 = scorer.score(b2, bank)

        assert res_batch.anomaly_map.shape == (2, 1, 256, 256)
        assert res_batch.image_scores.shape == (2,)
        assert res_batch.patch_scores.shape == (2, 1024)

        assert torch.allclose(res_batch.patch_scores[0], res_b1.patch_scores[0], atol=1e-5)
        assert torch.allclose(res_batch.patch_scores[1], res_b2.patch_scores[0], atol=1e-5)
        assert torch.allclose(res_batch.image_scores[0], res_b1.image_scores[0], atol=1e-5)
        assert torch.allclose(res_batch.image_scores[1], res_b2.image_scores[0], atol=1e-5)
        assert torch.allclose(res_batch.anomaly_map[0], res_b1.anomaly_map[0], atol=1e-5)
        assert torch.allclose(res_batch.anomaly_map[1], res_b2.anomaly_map[0], atol=1e-5)

    def test_2d_query_input_support(self) -> None:
        """Verifies 2D query tensor of shape (P, D) is automatically processed as single image (1, P, D)."""
        bank = PatchMemoryBank(category="tile", feature_dim=384)
        bank.add(torch.randn(30, 384), category="tile")

        scorer = PatchCoreScorer()
        query_2d = torch.randn(1024, 384)
        result = scorer.score(query_2d, bank)

        assert result.anomaly_map.shape == (1, 1, 256, 256)
        assert result.image_scores.shape == (1,)
        assert result.patch_scores.shape == (1, 1024)

    def test_scoring_strategies(self) -> None:
        """Verifies 'max', 'top_percentile', and 'mean' scoring strategies."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        # Bank has 1 point at origin
        bank.add(torch.zeros(1, 384), category="bottle")

        # 10 patches with distances 1.0, 2.0, ..., 10.0
        patches = torch.zeros(1, 10, 384)
        for i in range(10):
            patches[0, i, 0] = float(i + 1)

        # 1. Strategy = 'max'
        scorer_max = PatchCoreScorer(
            feature_dim=384, spatial_resolution=(2, 5), target_size=(10, 10), scoring_strategy="max"
        )
        res_max = scorer_max.score(patches, bank)
        assert pytest.approx(res_max.image_scores.item(), abs=1e-5) == 10.0

        # 2. Strategy = 'mean'
        scorer_mean = PatchCoreScorer(
            feature_dim=384, spatial_resolution=(2, 5), target_size=(10, 10), scoring_strategy="mean"
        )
        res_mean = scorer_mean.score(patches, bank)
        # Mean of 1..10 is 5.5
        assert pytest.approx(res_mean.image_scores.item(), abs=1e-5) == 5.5

        # 3. Strategy = 'top_percentile' with top 20% (k=2: 9.0 and 10.0 -> mean=9.5)
        scorer_top = PatchCoreScorer(
            feature_dim=384,
            spatial_resolution=(2, 5),
            target_size=(10, 10),
            scoring_strategy="top_percentile",
            top_percentile=0.20,
        )
        res_top = scorer_top.score(patches, bank)
        assert pytest.approx(res_top.image_scores.item(), abs=1e-5) == 9.5

    def test_invalid_feature_dimension_rejection(self) -> None:
        """Rejects query patches with feature dimension mismatch."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        bank.add(torch.randn(10, 384), category="bottle")

        scorer = PatchCoreScorer(feature_dim=384)
        query_bad_dim = torch.randn(1, 1024, 128)

        with pytest.raises(ScorerDimensionMismatchError, match="Feature dimension mismatch"):
            scorer.score(query_bad_dim, bank)

    def test_invalid_patch_count_rejection(self) -> None:
        """Rejects query patches with patch count mismatch."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        bank.add(torch.randn(10, 384), category="bottle")

        scorer = PatchCoreScorer(feature_dim=384, spatial_resolution=(32, 32))
        query_bad_patches = torch.randn(1, 512, 384)

        with pytest.raises(ScorerDimensionMismatchError, match="Patch count mismatch"):
            scorer.score(query_bad_patches, bank)

    def test_non_finite_query_rejection(self) -> None:
        """Rejects queries containing NaN or Inf."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        bank.add(torch.randn(10, 384), category="bottle")

        scorer = PatchCoreScorer()

        nan_query = torch.randn(1, 1024, 384)
        nan_query[0, 5, 10] = float("nan")
        with pytest.raises(ScorerInvalidInputError, match="non-finite"):
            scorer.score(nan_query, bank)

        inf_query = torch.randn(1, 1024, 384)
        inf_query[0, 10, 20] = float("inf")
        with pytest.raises(ScorerInvalidInputError, match="non-finite"):
            scorer.score(inf_query, bank)

    def test_invalid_rank_and_type_rejection(self) -> None:
        """Rejects non-tensors or tensors with rank != 2 and != 3."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        bank.add(torch.randn(10, 384), category="bottle")

        scorer = PatchCoreScorer()

        with pytest.raises(ScorerInvalidInputError, match="Expected query_patches to be a torch.Tensor"):
            scorer.score([[1.0, 2.0]], bank)  # type: ignore

        with pytest.raises(ScorerInvalidInputError, match="must be 2D .* or 3D"):
            scorer.score(torch.randn(384), bank)  # 1D

        with pytest.raises(ScorerInvalidInputError, match="must be 2D .* or 3D"):
            scorer.score(torch.randn(1, 2, 32, 384), bank)  # 4D

    def test_empty_memory_bank_rejection(self) -> None:
        """Rejects scoring against an empty memory bank."""
        empty_bank = PatchMemoryBank(category="bottle", feature_dim=384)
        scorer = PatchCoreScorer()
        query = torch.randn(1, 1024, 384)

        with pytest.raises(EmptyMemoryBankError, match="Cannot score against empty memory bank"):
            scorer.score(query, empty_bank)

    def test_non_memory_bank_type_rejection(self) -> None:
        """Rejects non-PatchMemoryBank instances."""
        scorer = PatchCoreScorer()
        query = torch.randn(1, 1024, 384)

        with pytest.raises(TypeError, match="Expected memory_bank to be an instance of PatchMemoryBank"):
            scorer.score(query, torch.randn(10, 384))  # type: ignore

    def test_category_isolation_enforcement(self) -> None:
        """Verifies CategoryMismatchError is raised when expected_category does not match bank."""
        bank = PatchMemoryBank(category="bottle", feature_dim=384)
        bank.add(torch.randn(20, 384), category="bottle")

        scorer = PatchCoreScorer()
        query = torch.randn(1, 1024, 384)

        # Mismatched category should fail
        with pytest.raises(CategoryMismatchError, match="Category mismatch in scorer"):
            scorer.score(query, bank, expected_category="metal_nut")

        # Matching category should succeed
        res = scorer.score(query, bank, expected_category="bottle")
        assert res.anomaly_map.shape == (1, 1, 256, 256)

    def test_scoring_determinism(self) -> None:
        """Verifies scoring identical inputs produces identical outputs."""
        bank = PatchMemoryBank(category="tile", feature_dim=384)
        bank.add(torch.randn(50, 384), category="tile")

        scorer = PatchCoreScorer()
        query = torch.randn(2, 1024, 384)

        res1 = scorer.score(query, bank)
        res2 = scorer.score(query, bank)

        assert torch.equal(res1.patch_scores, res2.patch_scores)
        assert torch.equal(res1.image_scores, res2.image_scores)
        assert torch.equal(res1.anomaly_map, res2.anomaly_map)


# =====================================================================
# 5. PatchCoreModel Orchestrator Tests
# =====================================================================

class TestPatchCoreModel:
    """Tests for unified PatchCoreModel orchestrator contracts, lifecycle, and serialization."""

    def test_initialization_approved_categories(self) -> None:
        """Verifies clean initialization for all approved product categories."""
        for cat in APPROVED_CATEGORIES:
            model = PatchCoreModel(category=cat, pretrained=False)
            assert model.category == cat
            assert not model.is_fitted
            assert model.feature_dim == 384
            assert model.spatial_resolution == (32, 32)
            assert model.target_size == (256, 256)
            assert model.sampling_ratio == 0.10
            assert model.chunk_size == 256
            assert model.scoring_strategy == "max"
            assert isinstance(model.feature_extractor, PatchCoreFeatureExtractor)
            assert isinstance(model.coreset_sampler, GreedyKCenterSampler)
            assert isinstance(model.scorer, PatchCoreScorer)
            assert isinstance(model.memory_bank, PatchMemoryBank)
            assert model.memory_bank.is_empty

    def test_model_with_authorized_pretrained_extractor(self) -> None:
        """Verifies PatchCoreModel initializes with authorized pretrained checkpoint."""
        model = PatchCoreModel(category="bottle", pretrained=True)
        assert model.feature_extractor.is_pretrained is True
        assert model.feature_extractor.weight_status == WeightStatus.PRETRAINED_CACHED


    def test_invalid_category_rejection(self) -> None:
        """Rejects unapproved or malformed category names."""
        for invalid_cat in ("screw", "leather", "wood"):
            with pytest.raises(InvalidCategoryError, match="not approved"):
                PatchCoreModel(category=invalid_cat, pretrained=False)

        for empty_cat in ("", "   "):
            with pytest.raises(InvalidCategoryError, match="non-empty string"):
                PatchCoreModel(category=empty_cat, pretrained=False)

        with pytest.raises(InvalidCategoryError, match="non-empty string"):
            PatchCoreModel(category=None, pretrained=False)  # type: ignore

    def test_component_injection_and_properties(self) -> None:
        """Verifies dependency injection of custom subcomponents."""
        extractor = PatchCoreFeatureExtractor(pretrained=False)
        sampler = GreedyKCenterSampler(sampling_ratio=0.05, random_state=99)
        scorer = PatchCoreScorer(scoring_strategy="top_percentile")
        bank = PatchMemoryBank(category="bottle", feature_dim=384)

        model = PatchCoreModel(
            category="bottle",
            feature_extractor=extractor,
            coreset_sampler=sampler,
            scorer=scorer,
            memory_bank=bank,
        )

        assert model.feature_extractor is extractor
        assert model.coreset_sampler is sampler
        assert model.scorer is scorer
        assert model.memory_bank is bank
        assert not model.is_fitted

    def test_injected_memory_bank_category_mismatch(self) -> None:
        """Rejects memory bank whose category does not match model category."""
        bank = PatchMemoryBank(category="metal_nut", feature_dim=384)
        with pytest.raises(CategoryMismatchError, match="does not match model category"):
            PatchCoreModel(category="bottle", memory_bank=bank, pretrained=False)

    def test_predict_unfitted_model_raises_error(self) -> None:
        """Rejects predict() when model is not fitted."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        dummy_img = torch.randn(1, 3, 256, 256)

        with pytest.raises(ModelNotFittedError, match="unfitted PatchCoreModel"):
            model.predict(dummy_img)

    def test_save_unfitted_model_raises_error(self, tmp_path: Path) -> None:
        """Rejects save() when model is not fitted."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        target = tmp_path / "model.pt"

        with pytest.raises(ModelNotFittedError, match="unfitted PatchCoreModel"):
            model.save(target)

    def test_fit_with_synthetic_dataloader(self) -> None:
        """Verifies fitting model with synthetic normal-only dataloader."""
        model = PatchCoreModel(category="bottle", pretrained=False, sampling_ratio=0.10)

        # Synthetic DataLoader yielding dicts matching PatchCoreDataset format
        train_batches = [
            {
                "image": torch.randn(2, 3, 256, 256),
                "category": ["bottle", "bottle"],
                "is_anomalous": [False, False],
            },
            {
                "image": torch.randn(2, 3, 256, 256),
                "category": ["bottle", "bottle"],
                "is_anomalous": [False, False],
            },
        ]

        fitted_model = model.fit(train_batches)
        assert fitted_model is model
        assert model.is_fitted
        assert not model.memory_bank.is_empty
        assert model.memory_bank.category == "bottle"

        # Check metadata
        meta = model.memory_bank.get_metadata()
        assert meta.extra_info.get("is_coreset") is True
        assert meta.extra_info.get("source_images") == 4
        # 4 images * 1024 patches = 4096 patches. 10% coreset = round(409.6) = 410 patches
        assert meta.extra_info.get("source_patches") == 4096
        assert meta.extra_info.get("coreset_patches") == 410
        assert len(model.memory_bank) == 410

    def test_empty_training_data_rejection(self) -> None:
        """Rejects fitting with an empty dataloader."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        with pytest.raises(EmptyTrainingDataError, match="yielded zero samples"):
            model.fit([])

    def test_fit_category_mismatch_rejection(self) -> None:
        """Rejects fitting when batch contains sample from a different category."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        bad_batches = [
            {
                "image": torch.randn(1, 3, 256, 256),
                "category": ["metal_nut"],
                "is_anomalous": [False],
            }
        ]
        with pytest.raises(CategoryMismatchError, match="Category mismatch in training batch"):
            model.fit(bad_batches)

    def test_fit_anomalous_samples_rejection(self) -> None:
        """Rejects fitting when training batch contains anomalous samples."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        defective_batches = [
            {
                "image": torch.randn(2, 3, 256, 256),
                "category": ["bottle", "bottle"],
                "is_anomalous": [False, True],
            }
        ]
        with pytest.raises(InvalidTrainingDataError, match="Protocol Violation"):
            model.fit(defective_batches)

    def test_predict_output_structure_and_shapes(self) -> None:
        """Verifies prediction output structure, types, and tensor shapes."""
        model = PatchCoreModel(category="tile", pretrained=False)
        train_batches = [
            {
                "image": torch.randn(2, 3, 256, 256),
                "category": ["tile", "tile"],
                "is_anomalous": [False, False],
            }
        ]
        model.fit(train_batches)

        # Batch prediction
        query_batch = torch.randn(3, 3, 256, 256)
        pred = model.predict(query_batch)

        assert isinstance(pred, PatchCorePrediction)
        assert pred.category == "tile"
        assert pred.anomaly_map.shape == (3, 1, 256, 256)
        assert pred.image_scores.shape == (3,)
        assert pred.patch_scores.shape == (3, 1024)
        assert (pred.anomaly_map >= 0.0).all()

    def test_predict_single_image_scalar_property(self) -> None:
        """Verifies prediction on single image (3D tensor) and image_score property."""
        model = PatchCoreModel(category="metal_nut", pretrained=False)
        train_batches = [torch.randn(2, 3, 256, 256)]
        model.fit(train_batches)

        single_img = torch.randn(3, 256, 256)
        pred = model.predict(single_img)

        assert pred.anomaly_map.shape == (1, 1, 256, 256)
        assert pred.image_scores.shape == (1,)
        assert isinstance(pred.image_score, float)

        # image_score raises ValueError if called on batch > 1
        batch_pred = model.predict(torch.randn(2, 3, 256, 256))
        with pytest.raises(ValueError, match="only valid for single-image predictions"):
            _ = batch_pred.image_score

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        """Verifies model save and load round-trip preserves state, metadata, and numerical predictions."""
        torch.manual_seed(42)
        model = PatchCoreModel(category="bottle", pretrained=False, sampling_ratio=0.05)
        train_data = [torch.randn(2, 3, 256, 256)]
        model.fit(train_data)

        # Save model
        target_path = tmp_path / "bottle_model.pt"
        saved_path = model.save(target_path)
        assert saved_path.is_file()

        # Load back model using the same feature extractor to verify round-trip fidelity
        loaded_model = PatchCoreModel.load(
            saved_path,
            category="bottle",
            feature_extractor=model.feature_extractor,
            pretrained=False,
        )

        assert loaded_model.is_fitted
        assert loaded_model.category == "bottle"
        assert len(loaded_model.memory_bank) == len(model.memory_bank)
        assert loaded_model.sampling_ratio == model.sampling_ratio

        # Verify numerical prediction equivalence
        test_img = torch.randn(1, 3, 256, 256)
        orig_pred = model.predict(test_img)
        loaded_pred = loaded_model.predict(test_img)

        assert torch.allclose(orig_pred.anomaly_map, loaded_pred.anomaly_map, atol=1e-5)
        assert torch.allclose(orig_pred.image_scores, loaded_pred.image_scores, atol=1e-5)
        assert torch.allclose(orig_pred.patch_scores, loaded_pred.patch_scores, atol=1e-5)

    def test_load_wrong_category_rejection(self, tmp_path: Path) -> None:
        """Rejects loading an artifact when expected category mismatches artifact category."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        model.fit([torch.randn(2, 3, 256, 256)])
        save_file = tmp_path / "bottle.pt"
        model.save(save_file)

        with pytest.raises(CategoryMismatchError, match="Category mismatch on load"):
            PatchCoreModel.load(save_file, category="metal_nut", pretrained=False)

    def test_load_corrupted_artifact_rejection(self, tmp_path: Path) -> None:
        """Rejects corrupted, tampered, or schema-invalid artifacts."""
        # 1. Non-existent file
        with pytest.raises(FileNotFoundError):
            PatchCoreModel.load(tmp_path / "non_existent.pt")

        # 2. Corrupted file (random bytes)
        corrupted_file = tmp_path / "corrupted.pt"
        corrupted_file.write_bytes(b"NOT_A_VALID_PYTORCH_TENSOR_OR_PICKLE")
        with pytest.raises(InvalidModelArtifactError, match="Failed to securely deserialize"):
            PatchCoreModel.load(corrupted_file)

        # 3. Payload with wrong model_type
        wrong_type_file = tmp_path / "wrong_type.pt"
        torch.save({"model_type": "UNetModel", "category": "bottle"}, wrong_type_file)
        with pytest.raises(InvalidModelArtifactError, match="model_type mismatch"):
            PatchCoreModel.load(wrong_type_file)

        # 4. Missing embeddings
        missing_emb_file = tmp_path / "missing_emb.pt"
        torch.save({"model_type": "PatchCoreModel", "category": "bottle"}, missing_emb_file)
        with pytest.raises(InvalidModelArtifactError, match="missing valid 'embeddings'"):
            PatchCoreModel.load(missing_emb_file)

    def test_evaluate_interface_with_auroc(self) -> None:
        """Verifies evaluate() correctly computes prediction distributions and AUROC metrics."""
        model = PatchCoreModel(category="bottle", pretrained=False)
        model.fit([torch.randn(2, 3, 256, 256)])

        # Synthetic evaluation batches with 2 normal samples and 2 defective samples with masks
        eval_batches = [
            {
                "image": torch.randn(2, 3, 256, 256),
                "category": ["bottle", "bottle"],
                "is_anomalous": [False, False],
                "mask": torch.zeros(2, 1, 256, 256),
            },
            {
                "image": torch.randn(2, 3, 256, 256),
                "category": ["bottle", "bottle"],
                "is_anomalous": [True, True],
                "mask": torch.ones(2, 1, 256, 256),
            },
        ]

        eval_res = model.evaluate(eval_batches)

        assert isinstance(eval_res, PatchCoreEvaluationResult)
        assert eval_res.category == "bottle"
        assert eval_res.num_samples == 4
        assert eval_res.num_normal == 2
        assert eval_res.num_anomalous == 2
        assert len(eval_res.image_scores) == 4
        assert len(eval_res.ground_truth_labels) == 4
        assert eval_res.image_auroc is not None
        assert 0.0 <= eval_res.image_auroc <= 1.0
        assert eval_res.pixel_auroc is not None
        assert 0.0 <= eval_res.pixel_auroc <= 1.0

    def test_evaluate_empty_dataloader_rejection(self) -> None:
        """Rejects evaluation on empty dataloader."""
        model = PatchCoreModel(category="tile", pretrained=False)
        model.fit([torch.randn(2, 3, 256, 256)])

        with pytest.raises(EmptyTrainingDataError, match="yielded 0 samples"):
            model.evaluate([])

    def test_evaluate_unfitted_model_rejection(self) -> None:
        """Rejects evaluation on unfitted model."""
        model = PatchCoreModel(category="tile", pretrained=False)
        dummy_batches = [{"image": torch.randn(1, 3, 256, 256), "category": ["tile"]}]

        with pytest.raises(ModelNotFittedError, match="unfitted PatchCoreModel"):
            model.evaluate(dummy_batches)

    def test_prediction_determinism(self) -> None:
        """Verifies repeated predictions on identical input yield bit-for-bit identical outputs."""
        model = PatchCoreModel(category="metal_nut", pretrained=False)
        model.fit([torch.randn(2, 3, 256, 256)])

        test_img = torch.randn(2, 3, 256, 256)
        pred1 = model.predict(test_img)
        pred2 = model.predict(test_img)

        assert torch.equal(pred1.anomaly_map, pred2.anomaly_map)
        assert torch.equal(pred1.image_scores, pred2.image_scores)
        assert torch.equal(pred1.patch_scores, pred2.patch_scores)


# =====================================================================
# 6. Real Category Memory Banks Validation Tests
# =====================================================================

class TestCategoryMemoryBanksValidation:
    """Validates real generated category memory banks and model artifacts (Phase 4B.6)."""

    ARTIFACTS_DIR = Path("artifacts/models/patchcore")
    CATEGORIES_CONFIG = {
        "bottle": {"train_imgs": 167, "coreset_k": 1710},
        "metal_nut": {"train_imgs": 176, "coreset_k": 1802},
        "tile": {"train_imgs": 184, "coreset_k": 1884},
    }

    def test_artifacts_existence_and_sizes(self) -> None:
        """Verifies both model and standalone bank artifacts exist for each approved category."""
        for cat, cfg in self.CATEGORIES_CONFIG.items():
            model_path = self.ARTIFACTS_DIR / f"patchcore_{cat}.pt"
            bank_path = self.ARTIFACTS_DIR / f"memory_bank_{cat}.pt"

            assert model_path.is_file(), f"Missing model artifact: {model_path}"
            assert bank_path.is_file(), f"Missing memory bank artifact: {bank_path}"

            # Verify non-trivial size (> 2.0 MB)
            assert model_path.stat().st_size > 2 * 1024 * 1024
            assert bank_path.stat().st_size > 2 * 1024 * 1024

    def test_model_loading_and_metadata_integrity(self) -> None:
        """Verifies loading each category model artifact and validating metadata contracts."""
        for cat, cfg in self.CATEGORIES_CONFIG.items():
            model_path = self.ARTIFACTS_DIR / f"patchcore_{cat}.pt"
            model = PatchCoreModel.load(model_path, category=cat, pretrained=False)

            assert model.is_fitted is True
            assert model.category == cat
            assert model.feature_dim == 384
            assert model.spatial_resolution == (32, 32)
            assert model.target_size == (256, 256)
            assert model.sampling_ratio == 0.01

            bank = model.memory_bank
            assert bank.category == cat
            assert len(bank) == cfg["coreset_k"]
            assert bank.feature_dim == 384

            embeddings = bank.get_embeddings(clone=False)
            assert embeddings.shape == (cfg["coreset_k"], 384)
            assert torch.isfinite(embeddings).all()
            assert not torch.isnan(embeddings).any()

    def test_memory_bank_loading_and_defensive_cloning(self) -> None:
        """Verifies standalone memory bank loading and defensive cloning protection."""
        for cat, cfg in self.CATEGORIES_CONFIG.items():
            bank_path = self.ARTIFACTS_DIR / f"memory_bank_{cat}.pt"
            bank = PatchMemoryBank.load(bank_path, expected_category=cat)

            assert bank.category == cat
            assert len(bank) == cfg["coreset_k"]
            assert bank.feature_dim == 384

            # Verify defensive cloning on property access
            emb_copy = bank.embeddings
            orig_val = emb_copy[0, 0].item()
            emb_copy[0, 0] = 9999.0
            assert bank.get_embeddings(clone=False)[0, 0].item() == orig_val

    def test_category_isolation_cross_rejection(self) -> None:
        """Verifies cross-category artifact loading is rejected across all pairs."""
        cats = list(self.CATEGORIES_CONFIG.keys())
        for i, cat_a in enumerate(cats):
            for cat_b in cats:
                if cat_a == cat_b:
                    continue
                model_path = self.ARTIFACTS_DIR / f"patchcore_{cat_a}.pt"
                with pytest.raises(CategoryMismatchError, match="Category mismatch on load"):
                    PatchCoreModel.load(model_path, category=cat_b, pretrained=False)

                bank_path = self.ARTIFACTS_DIR / f"memory_bank_{cat_a}.pt"
                with pytest.raises(CategoryMismatchError, match="Category mismatch on load"):
                    PatchMemoryBank.load(bank_path, expected_category=cat_b)

    def test_inference_compatibility_with_loaded_model(self) -> None:
        """Verifies inference execution using loaded real-data model artifacts."""
        for cat in self.CATEGORIES_CONFIG.keys():
            model_path = self.ARTIFACTS_DIR / f"patchcore_{cat}.pt"
            model = PatchCoreModel.load(model_path, category=cat, pretrained=False)

            # Test inference with synthetic query
            dummy_query = torch.randn(1, 3, 256, 256)
            pred = model.predict(dummy_query)

            assert pred.category == cat
            assert pred.anomaly_map.shape == (1, 1, 256, 256)
            assert pred.image_scores.shape == (1,)
            assert pred.patch_scores.shape == (1, 1024)
            assert (pred.anomaly_map >= 0.0).all()
            assert isinstance(pred.image_score, float)


class TestPatchCoreEvaluationPipeline:
    """Comprehensive unit test suite for Phase 4C.1 PatchCore evaluation pipeline and metric suite.

    Verifies:
    1. Metric mathematical correctness on known synthetic fixtures (perfect, inverted, random).
    2. Single-class metric handling (returning None without crashing or fabricating values).
    3. Input validation and error propagation.
    4. Mask alignment and binary nearest-neighbor resizing.
    5. Split isolation and pairwise disjointness of Protocol A manifests.
    6. Category boundary enforcement in PatchCoreEvaluator.
    7. Evaluator reproducibility and consistency.
    8. Structured JSON report serialization and deserialization.
    """

    def test_image_auroc_metric_known_synthetic_fixtures(self) -> None:
        """Verifies compute_image_auroc against analytically known synthetic distributions."""
        # 1. Perfect separation (AUROC = 1.0)
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        auroc = compute_image_auroc(labels, scores)
        assert auroc is not None
        assert abs(auroc - 1.0) < 1e-6

        # 2. Inverted separation (AUROC = 0.0)
        inv_scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
        inv_auroc = compute_image_auroc(labels, inv_scores)
        assert inv_auroc is not None
        assert abs(inv_auroc - 0.0) < 1e-6

        # 3. Known intermediate separation
        labels_mixed = [0, 0, 1, 1]
        scores_mixed = [0.1, 0.4, 0.2, 0.5]  # FP at rank 2
        # ranks: 0.1(0), 0.2(1), 0.4(0), 0.5(1) -> AUROC = 0.75
        auroc_mixed = compute_image_auroc(labels_mixed, scores_mixed)
        assert auroc_mixed is not None
        assert abs(auroc_mixed - 0.75) < 1e-6

    def test_image_auroc_single_class_returns_none(self) -> None:
        """Verifies that single-class distributions return None rather than raising an uncaught error."""
        # All normal
        labels_all_zero = [0, 0, 0, 0]
        scores_all_zero = [0.1, 0.3, 0.2, 0.5]
        assert compute_image_auroc(labels_all_zero, scores_all_zero) is None

        # All anomalous
        labels_all_one = [1, 1, 1, 1]
        scores_all_one = [0.8, 0.9, 0.7, 0.6]
        assert compute_image_auroc(labels_all_one, scores_all_one) is None

    def test_image_auroc_input_validation(self) -> None:
        """Verifies input validation on compute_image_auroc."""
        # Empty inputs
        with pytest.raises(InvalidEvaluationDataError, match="empty"):
            compute_image_auroc([], [])

        # Length mismatch
        with pytest.raises(InvalidEvaluationDataError, match="Length mismatch"):
            compute_image_auroc([0, 1], [0.5])

        # NaN / Inf in scores
        with pytest.raises(MetricComputationError, match="NaN or Inf"):
            compute_image_auroc([0, 1], [0.2, float("nan")])

        with pytest.raises(MetricComputationError, match="NaN or Inf"):
            compute_image_auroc([0, 1], [float("inf"), 0.5])

    def test_pixel_auroc_and_ap_synthetic_fixtures(self) -> None:
        """Verifies Pixel AUROC and Pixel AP on synthetic 2D binary masks and anomaly maps."""
        import numpy as np

        # Create two 4x4 images: 1 normal, 1 defective
        # Sample 0: normal (all zeros)
        mask_0 = np.zeros((4, 4), dtype=np.float32)
        map_0 = np.full((4, 4), 0.1, dtype=np.float32)

        # Sample 1: defective (top-left 2x2 corner is defect)
        mask_1 = np.zeros((4, 4), dtype=np.float32)
        mask_1[:2, :2] = 1.0
        map_1 = np.full((4, 4), 0.2, dtype=np.float32)
        map_1[:2, :2] = 0.9  # Defect pixels have significantly higher anomaly map values

        masks = [mask_0, mask_1]
        maps = [map_0, map_1]

        # Perfect defect localization
        px_auroc = compute_pixel_auroc(masks, maps)
        assert px_auroc is not None
        assert abs(px_auroc - 1.0) < 1e-6

        px_ap = compute_pixel_ap(masks, maps)
        assert px_ap is not None
        assert abs(px_ap - 1.0) < 1e-6

    def test_pixel_metrics_single_class_returns_none(self) -> None:
        """Verifies that pixel AUROC and AP return None when masks contain exclusively normal pixels."""
        import numpy as np

        # Only normal masks
        mask_0 = np.zeros((8, 8), dtype=np.float32)
        map_0 = np.random.uniform(0.1, 0.4, (8, 8)).astype(np.float32)

        assert compute_pixel_auroc([mask_0], [map_0]) is None
        assert compute_pixel_ap([mask_0], [map_0]) is None

    def test_aupro_synthetic_fixtures(self) -> None:
        """Verifies AUPRO computation on known multi-region synthetic fixtures."""
        import numpy as np

        # Construct 16x16 image with 2 distinct connected defect regions
        mask = np.zeros((16, 16), dtype=np.float32)
        mask[2:5, 2:5] = 1.0   # Region 1: 3x3 patch
        mask[10:14, 10:14] = 1.0  # Region 2: 4x4 patch

        # Perfect anomaly map: high scores on defect regions, low scores on background
        anom_map = np.full((16, 16), 0.1, dtype=np.float32)
        anom_map[2:5, 2:5] = 0.8
        anom_map[10:14, 10:14] = 0.9

        aupro = compute_aupro([mask], [anom_map], max_fpr=0.30)
        assert aupro is not None
        assert abs(aupro - 1.0) < 1e-2

        # Single class (no defect regions)
        empty_mask = np.zeros((16, 16), dtype=np.float32)
        empty_map = np.full((16, 16), 0.2, dtype=np.float32)
        assert compute_aupro([empty_mask], [empty_map]) is None

        # Invalid max_fpr parameter
        with pytest.raises(ValueError, match="max_fpr"):
            compute_aupro([mask], [anom_map], max_fpr=-0.1)
        with pytest.raises(ValueError, match="max_fpr"):
            compute_aupro([mask], [anom_map], max_fpr=1.5)

    def test_mask_nearest_neighbor_resizing_binary_integrity(self) -> None:
        """Verifies MaskProcessor strictly maintains binary {0.0, 1.0} labels via nearest-neighbor resizing."""
        from PIL import Image
        import numpy as np
        from src.preprocessing.mask_processor import MaskProcessor

        processor = MaskProcessor()

        # Create a synthetic 100x100 mask with single-pixel line defect
        raw_arr = np.zeros((100, 100), dtype=np.uint8)
        raw_arr[50, :] = 255  # 1-pixel horizontal stripe
        pil_mask = Image.fromarray(raw_arr, mode="L")

        prep = processor.process_mask(pil_mask, target_size=(256, 256))
        tensor = prep.tensor

        assert tensor.shape == (1, 256, 256)
        unique_vals = set(torch.unique(tensor).tolist())
        assert unique_vals.issubset({0.0, 1.0}), f"Detected non-binary values: {unique_vals}"

    def test_split_isolation_and_manifest_disjointness(self) -> None:
        """Verifies pairwise disjointness between train, val, and test manifests for Protocol A."""
        import json
        manifest_dir = Path("data/splits/protocol_a_patchcore")
        if not (manifest_dir / "train_manifest.json").is_file():
            pytest.skip("Manifest files not present in workspace.")

        with open(manifest_dir / "train_manifest.json", "r", encoding="utf-8") as f:
            train_recs = json.load(f)["records"]
        with open(manifest_dir / "val_manifest.json", "r", encoding="utf-8") as f:
            val_recs = json.load(f)["records"]
        with open(manifest_dir / "test_manifest.json", "r", encoding="utf-8") as f:
            test_recs = json.load(f)["records"]

        train_imgs = {r["image_path"] for r in train_recs}
        val_imgs = {r["image_path"] for r in val_recs}
        test_imgs = {r["image_path"] for r in test_recs}

        assert len(train_imgs & val_imgs) == 0, "Train and Val splits share overlapping images!"
        assert len(train_imgs & test_imgs) == 0, "Train and Test splits share overlapping images!"
        assert len(val_imgs & test_imgs) == 0, "Val and Test splits share overlapping images!"

        # Protocol A validation split contains exclusively normal samples
        for r in val_recs:
            assert not r["is_anomalous"], f"Protocol A validation record is anomalous: {r['image_path']}"
            assert r["mask_path"] is None

    def test_category_isolation_in_evaluator(self) -> None:
        """Verifies evaluator strictly rejects records from a category different from model category."""
        evaluator = PatchCoreEvaluator()

        # Build a fitted synthetic bottle model
        model = PatchCoreModel(category="bottle", pretrained=False)
        dummy_dataloader = [torch.randn(2, 3, 256, 256)]
        model.fit(dummy_dataloader)

        # Record with 'metal_nut' category
        mismatched_record = {
            "category": "metal_nut",
            "image_path": "metal_nut/train/good/000.png",
            "mask_path": None,
            "is_anomalous": False,
        }

        with pytest.raises(InvalidEvaluationDataError, match="Category mismatch in evaluation record"):
            evaluator.evaluate_category(
                model=model,
                records=[mismatched_record],
                dataset_root="data/raw/mvtec_ad",
            )

    def test_evaluator_unfitted_model_rejection(self) -> None:
        """Verifies evaluator raises ModelNotFittedError when given an unfitted model."""
        evaluator = PatchCoreEvaluator()
        unfitted_model = PatchCoreModel(category="tile", pretrained=False)

        dummy_record = {
            "category": "tile",
            "image_path": "tile/train/good/000.png",
            "mask_path": None,
            "is_anomalous": False,
        }

        with pytest.raises(ModelNotFittedError, match="unfitted"):
            evaluator.evaluate_category(
                model=unfitted_model,
                records=[dummy_record],
                dataset_root="data/raw/mvtec_ad",
            )

    def test_report_serialization_and_deserialization(self) -> None:
        """Verifies that AggregateEvaluationReport serializes to valid JSON and preserves all fields."""
        import json
        from src.models.patchcore.evaluation import (
            AggregateEvaluationReport,
            CategoryEvaluationResult,
        )

        cat_res = CategoryEvaluationResult(
            category="bottle",
            num_samples=42,
            num_normal=42,
            num_anomalous=0,
            image_auroc=None,
            pixel_auroc=None,
            pixel_ap=None,
            aupro=None,
            eval_time_seconds=4.5,
            model_artifact_path="artifacts/models/patchcore/patchcore_bottle.pt",
            model_artifact_sha256="abc123def456",
            image_scores_min=2.5,
            image_scores_max=3.8,
            image_scores_mean=3.1,
            image_scores_std=0.2,
            configuration={"scoring_strategy": "max"},
        )

        report = AggregateEvaluationReport(
            evaluation_name="test_report",
            split_name="val",
            protocol="Protocol A",
            evaluated_at_utc="2026-11-30T00:00:00+00:00",
            total_samples=42,
            total_normal=42,
            total_anomalous=0,
            mean_image_auroc=None,
            mean_pixel_auroc=None,
            mean_pixel_ap=None,
            mean_aupro=None,
            total_eval_time_seconds=4.5,
            categories={"bottle": cat_res},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "test_report.json"
            saved_path = report.save_json(out_file)
            assert saved_path.is_file()

            with open(saved_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            assert loaded["evaluation_name"] == "test_report"
            assert loaded["split_name"] == "val"
            assert loaded["total_samples"] == 42
            assert loaded["mean_image_auroc"] is None
            assert "bottle" in loaded["categories"]
            assert loaded["categories"]["bottle"]["model_artifact_sha256"] == "abc123def456"


# =====================================================================
# 8. Calibration & Decision Policy Tests
# =====================================================================

class TestPatchCoreCalibration:
    """Comprehensive unit tests for PatchCore threshold calibration and decision policy."""

    def test_calibration_config_bounds(self) -> None:
        """Verifies CalibrationConfig validates target FPR bounds and quantile methods."""
        # Valid configs
        cfg1 = CalibrationConfig(nominal_fpr_target=0.01, quantile_method="linear")
        assert cfg1.nominal_fpr_target == 0.01
        assert cfg1.quantile_method == "linear"

        cfg2 = CalibrationConfig(nominal_fpr_target=0.05, quantile_method="higher")
        assert cfg2.nominal_fpr_target == 0.05

        # Invalid alpha <= 0
        with pytest.raises(InvalidThresholdError, match="nominal_fpr_target"):
            CalibrationConfig(nominal_fpr_target=0.0)

        with pytest.raises(InvalidThresholdError, match="nominal_fpr_target"):
            CalibrationConfig(nominal_fpr_target=-0.05)

        # Invalid alpha >= 1
        with pytest.raises(InvalidThresholdError, match="nominal_fpr_target"):
            CalibrationConfig(nominal_fpr_target=1.0)

        with pytest.raises(InvalidThresholdError, match="nominal_fpr_target"):
            CalibrationConfig(nominal_fpr_target=1.05)

        # Invalid quantile method
        with pytest.raises(InvalidThresholdError, match="quantile_method"):
            CalibrationConfig(nominal_fpr_target=0.01, quantile_method="invalid_method")

    def test_calibrator_invalid_category_rejection(self) -> None:
        """Verifies calibrator strictly rejects unapproved categories."""
        calibrator = PatchCoreThresholdCalibrator()
        scores = [1.0, 2.0, 3.0]

        with pytest.raises(InvalidCalibrationDataError, match="invalid"):
            calibrator.compute_threshold_from_scores(category="hazelnut", scores=scores)

        with pytest.raises(InvalidCalibrationDataError, match="invalid"):
            calibrator.compute_threshold_from_scores(category="zipper", scores=scores)

        with pytest.raises(InvalidCalibrationDataError, match="invalid"):
            calibrator.compute_threshold_from_scores(category="", scores=scores)

    def test_calibrator_empty_and_single_sample(self) -> None:
        """Verifies calibrator handles empty and single-sample score lists."""
        calibrator = PatchCoreThresholdCalibrator()

        # Empty scores must fail
        with pytest.raises(InvalidCalibrationDataError, match="empty"):
            calibrator.compute_threshold_from_scores(category="bottle", scores=[])

        # Single sample is valid
        res = calibrator.compute_threshold_from_scores(category="bottle", scores=[4.25])
        assert res.num_calibration_samples == 1
        assert res.threshold == pytest.approx(4.25)
        assert res.score_min == pytest.approx(4.25)
        assert res.score_max == pytest.approx(4.25)
        assert res.score_mean == pytest.approx(4.25)
        assert res.score_std == pytest.approx(0.0)

    def test_calibrator_non_finite_scores_rejection(self) -> None:
        """Verifies calibrator rejects sequences containing NaN or Inf."""
        calibrator = PatchCoreThresholdCalibrator()

        with pytest.raises(InvalidCalibrationDataError, match="non-finite"):
            calibrator.compute_threshold_from_scores(
                category="metal_nut",
                scores=[1.0, float("nan"), 3.0],
            )

        with pytest.raises(InvalidCalibrationDataError, match="non-finite"):
            calibrator.compute_threshold_from_scores(
                category="metal_nut",
                scores=[1.0, float("inf"), 3.0],
            )

        with pytest.raises(InvalidCalibrationDataError, match="non-finite"):
            calibrator.compute_threshold_from_scores(
                category="metal_nut",
                scores=[-float("inf"), 2.0, 3.0],
            )

    def test_quantile_methods_ordering(self) -> None:
        """Verifies that lower <= linear <= higher holds for quantile estimation."""
        scores = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

        calib_lower = PatchCoreThresholdCalibrator(
            CalibrationConfig(nominal_fpr_target=0.05, quantile_method="lower")
        )
        calib_linear = PatchCoreThresholdCalibrator(
            CalibrationConfig(nominal_fpr_target=0.05, quantile_method="linear")
        )
        calib_higher = PatchCoreThresholdCalibrator(
            CalibrationConfig(nominal_fpr_target=0.05, quantile_method="higher")
        )

        thresh_lower = calib_lower.compute_threshold_from_scores("tile", scores).threshold
        thresh_linear = calib_linear.compute_threshold_from_scores("tile", scores).threshold
        thresh_higher = calib_higher.compute_threshold_from_scores("tile", scores).threshold

        assert thresh_lower <= thresh_linear <= thresh_higher
        assert thresh_lower == 9.0
        assert thresh_higher == 10.0
        assert thresh_linear == pytest.approx(9.55)

    def test_calibration_determinism(self) -> None:
        """Verifies that calibration is strictly deterministic given the same inputs."""
        import numpy as np
        rng = np.random.default_rng(42)
        scores = rng.normal(loc=3.0, scale=0.25, size=45).tolist()

        calibrator = PatchCoreThresholdCalibrator(CalibrationConfig(nominal_fpr_target=0.01))
        res1 = calibrator.compute_threshold_from_scores("bottle", scores)
        res2 = calibrator.compute_threshold_from_scores("bottle", scores)

        assert res1.threshold == res2.threshold
        assert res1.score_mean == res2.score_mean
        assert res1.score_std == res2.score_std
        assert res1.validation_exceedance_rate == res2.validation_exceedance_rate

    def test_json_serialization_roundtrip(self) -> None:
        """Verifies CalibrationResult serialization and deserialization preserves all metadata."""
        import tempfile
        from pathlib import Path

        thresh_bottle = CategoryThreshold(
            category="bottle",
            threshold=3.6533,
            nominal_fpr_target=0.01,
            quantile_method="linear",
            num_calibration_samples=42,
            score_min=2.712,
            score_max=3.697,
            score_mean=3.129,
            score_std=0.227,
            validation_exceedance_rate=0.0238,
            calibrated_at_utc="2026-11-30T12:00:00+00:00",
            model_artifact_sha256="abc856d",
            statistical_limitations="Empirical step 2.38%",
        )

        calib_result = CalibrationResult(
            calibration_id="test_calib_result",
            calibrated_at_utc="2026-11-30T12:00:00+00:00",
            dataset_split="val",
            protocol="Protocol A",
            config=CalibrationConfig(nominal_fpr_target=0.01, quantile_method="linear"),
            category_thresholds={"bottle": thresh_bottle},
            metadata={"source_manifest": "val_manifest.json"},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "calibration.json"
            calib_result.save_json(out_file)
            assert out_file.is_file()

            loaded = CalibrationResult.load_json(out_file)
            assert loaded.calibration_id == calib_result.calibration_id
            assert loaded.dataset_split == "val"
            assert loaded.protocol == "Protocol A"
            assert loaded.config.nominal_fpr_target == 0.01
            assert loaded.config.quantile_method == "linear"
            assert "bottle" in loaded.category_thresholds

            t_loaded = loaded.category_thresholds["bottle"]
            assert t_loaded.category == "bottle"
            assert t_loaded.threshold == pytest.approx(3.6533)
            assert t_loaded.num_calibration_samples == 42
            assert t_loaded.model_artifact_sha256 == "abc856d"
            assert t_loaded.statistical_limitations == "Empirical step 2.38%"

    def test_decision_policy_evaluation(self) -> None:
        """Verifies operational decision policy logic and boundary conditions."""
        thresholds = {
            "bottle": 3.65,
            "metal_nut": 4.65,
            "tile": 4.60,
        }
        policy = PatchCoreDecisionPolicy(thresholds)

        # Normal score (below threshold)
        dec_normal = policy.evaluate("bottle", 3.10)
        assert isinstance(dec_normal, InspectionDecision)
        assert dec_normal.category == "bottle"
        assert dec_normal.anomaly_score == pytest.approx(3.10)
        assert dec_normal.threshold == pytest.approx(3.65)
        assert dec_normal.is_anomaly is False
        assert dec_normal.confidence_margin == pytest.approx(-0.55)

        # Anomaly score (above threshold)
        dec_anom = policy.evaluate("bottle", 5.20)
        assert dec_anom.is_anomaly is True
        assert dec_anom.confidence_margin == pytest.approx(1.55)

        # Boundary condition (exact threshold equality) -> normal
        dec_boundary = policy.evaluate("bottle", 3.65)
        assert dec_boundary.is_anomaly is False
        assert dec_boundary.confidence_margin == pytest.approx(0.0)

        # Unknown category rejection
        with pytest.raises(InvalidThresholdError, match="Unknown category"):
            policy.evaluate("wood", 2.0)

        # Uncalibrated category query
        partial_policy = PatchCoreDecisionPolicy({"bottle": 3.65})
        with pytest.raises(InvalidThresholdError, match="No calibrated threshold configured"):
            partial_policy.evaluate("tile", 2.0)

        # Non-finite score rejection
        with pytest.raises(InvalidThresholdError, match="non-finite"):
            policy.evaluate("bottle", float("nan"))

    def test_manifest_leakage_safeguards(self) -> None:
        """Verifies calibrator rejects test manifests and anomalous records."""
        calibrator = PatchCoreThresholdCalibrator()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Reject manifest with 'test' in filename
            test_manifest = Path(tmp_dir) / "test_manifest.json"
            test_manifest.write_text('{"split_name": "test", "records": []}', encoding="utf-8")

            with pytest.raises(InvalidCalibrationDataError, match="Attempted to calibrate using test manifest"):
                calibrator.calibrate_from_validation(
                    models={},
                    val_manifest_path=test_manifest,
                    dataset_root=tmp_dir,
                )

            # 2. Reject manifest with anomalous records
            contaminated_manifest = Path(tmp_dir) / "val_manifest.json"
            contaminated_data = {
                "split_name": "val",
                "protocol": "Protocol A",
                "records": [
                    {
                        "category": "bottle",
                        "image_path": "bottle/broken_large/000.png",
                        "mask_path": "bottle/ground_truth/broken_large/000_mask.png",
                        "is_anomalous": True,
                    }
                ],
            }
            import json
            contaminated_manifest.write_text(json.dumps(contaminated_data), encoding="utf-8")

            with pytest.raises(InvalidCalibrationDataError, match="exclusively normal"):
                calibrator.calibrate_from_validation(
                    models={},
                    val_manifest_path=contaminated_manifest,
                    dataset_root=tmp_dir,
                )

    def test_model_immutability_during_calibration(self) -> None:
        """Verifies calibration does not modify model weights, memory banks, or parameters."""
        import hashlib
        model = PatchCoreModel(category="bottle", pretrained=False)
        # Populate with dummy training data
        torch.manual_seed(42)
        dummy_patches = torch.randn(20, 384)
        model.memory_bank.add(dummy_patches, category="bottle")

        # Hash memory bank tensor
        bank_hash_before = hashlib.sha256(
            model.memory_bank.embeddings.numpy().tobytes()
        ).hexdigest()

        # Extract model state dict hash
        state_bytes_before = b"".join(
            p.detach().cpu().numpy().tobytes()
            for p in model.feature_extractor.parameters()
        )
        state_hash_before = hashlib.sha256(state_bytes_before).hexdigest()

        # Run calibration compute_threshold_from_scores
        calibrator = PatchCoreThresholdCalibrator()
        scores = [2.5, 2.8, 3.1, 3.4, 3.6]
        thresh = calibrator.compute_threshold_from_scores("bottle", scores)
        assert thresh.threshold > 0.0

        # Verify state is completely unchanged
        bank_hash_after = hashlib.sha256(
            model.memory_bank.embeddings.numpy().tobytes()
        ).hexdigest()
        state_bytes_after = b"".join(
            p.detach().cpu().numpy().tobytes()
            for p in model.feature_extractor.parameters()
        )
        state_hash_after = hashlib.sha256(state_bytes_after).hexdigest()

        assert bank_hash_before == bank_hash_after
        assert state_hash_before == state_hash_after


# =====================================================================
# 9. Unified Inspection Service & Integration Hardening Tests
# =====================================================================

class TestPatchCoreIntegrationHardening:
    """Unit and isolated integration tests for hardened calibration & PatchCoreInspectionService."""

    @staticmethod
    def _build_synthetic_service(
        tmp_path: Path,
        *,
        thresholds: dict[str, float] | None = None,
        override_checksums: dict[str, str] | None = None,
    ) -> tuple[PatchCoreInspectionService, dict[str, PatchCoreModel], dict[str, str]]:
        """Creates a deterministic synthetic 3-category inspection service with matching checksums."""
        import hashlib
        torch.manual_seed(7)
        shared_ext = PatchCoreFeatureExtractor(pretrained=False, device="cpu")

        cat_thresholds = thresholds or {
            "bottle": 2.0,
            "metal_nut": 5.0,
            "tile": 8.0,
        }
        models: dict[str, PatchCoreModel] = {}
        checksums: dict[str, str] = {}
        thresh_objs: dict[str, CategoryThreshold] = {}

        # Populate distinct memory banks per category so cross-category routing is observable
        offsets = {"bottle": 0.0, "metal_nut": 3.0, "tile": 6.0}
        for cat in APPROVED_CATEGORIES:
            m = PatchCoreModel(
                category=cat,
                feature_extractor=shared_ext,
                sampling_ratio=0.1,
                device="cpu",
            )
            torch.manual_seed(100 + len(cat))
            patches = torch.full((24, 384), offsets[cat]) + 0.05 * torch.randn(24, 384)
            m.memory_bank.add(patches, category=cat)
            m._is_fitted = True

            art_path = tmp_path / f"patchcore_{cat}.pt"
            m.save(art_path)
            sha = hashlib.sha256(art_path.read_bytes()).hexdigest()
            checksums[cat] = override_checksums[cat] if (override_checksums and cat in override_checksums) else sha
            models[cat] = m

            t_val = float(cat_thresholds[cat])
            thresh_objs[cat] = CategoryThreshold(
                category=cat,
                threshold=t_val,
                nominal_fpr_target=0.01,
                quantile_method="linear",
                num_calibration_samples=42,
                score_min=t_val - 1.0,
                score_max=t_val + 0.1,
                score_mean=t_val - 0.5,
                score_std=0.2,
                validation_exceedance_rate=0.0238,
                calibrated_at_utc="2026-12-01T00:00:00+00:00",
                model_artifact_sha256=sha,
                statistical_limitations="Synthetic unit test calibration fixture.",
            )

        calib = CalibrationResult(
            calibration_id="synthetic_unit_calib",
            calibrated_at_utc="2026-12-01T00:00:00+00:00",
            dataset_split="val",
            protocol="Protocol A",
            config=CalibrationConfig(nominal_fpr_target=0.01, quantile_method="linear"),
            category_thresholds=thresh_objs,
        )
        service = PatchCoreInspectionService(
            models=models,
            calibration=calib,
            model_checksums=checksums,
            feature_extractor=shared_ext,
            allow_unpretrained_for_testing=True,
        )
        return service, models, checksums

    def test_calibration_json_dual_schema_compatibility(self, tmp_path: Path) -> None:
        """Verifies CalibrationResult.load_json loads both compact deployable and full report schemas."""
        import json

        compact_payload = {
            "version": "1.0.0",
            "protocol": "Protocol A",
            "dataset_split": "val",
            "calibrated_at_utc": "2026-11-30T12:45:06+00:00",
            "nominal_fpr_target": 0.01,
            "quantile_method": "linear",
            "categories": {
                cat: {
                    "threshold": idx + 3.5,
                    "num_calibration_samples": 42 + idx,
                    "validation_exceedance_rate": 0.023,
                    "score_mean": 3.1,
                    "score_std": 0.2,
                    "score_min": 2.7,
                    "score_max": 3.7,
                    "model_artifact_sha256": f"{cat}_sha256",
                }
                for idx, cat in enumerate(APPROVED_CATEGORIES)
            },
            "reference_comparison_5pct_thresholds": {
                "bottle": 3.52,
                "metal_nut": 4.45,
                "tile": 4.36,
            },
        }
        compact_p = tmp_path / "calibrated_thresholds.json"
        compact_p.write_text(json.dumps(compact_payload), encoding="utf-8")

        loaded = CalibrationResult.load_json(compact_p, require_all_approved=True)
        assert set(loaded.category_thresholds.keys()) == set(APPROVED_CATEGORIES)
        assert loaded.category_thresholds["bottle"].threshold == pytest.approx(3.5)
        assert loaded.category_thresholds["metal_nut"].threshold == pytest.approx(4.5)
        assert loaded.category_thresholds["tile"].threshold == pytest.approx(5.5)
        assert loaded.category_thresholds["bottle"].model_artifact_sha256 == "bottle_sha256"
        assert "1/N" in loaded.category_thresholds["bottle"].statistical_limitations
        assert "reference_comparison_5pct_thresholds" in loaded.metadata

    def test_calibration_rejects_empty_missing_unknown_and_nonfinite(self, tmp_path: Path) -> None:
        """Verifies CalibrationResult.load_json & PatchCoreDecisionPolicy never fail silently."""
        import json

        # 1. Empty categories mapping must raise
        empty_p = tmp_path / "empty_cats.json"
        empty_p.write_text(
            json.dumps({
                "version": "1.0.0",
                "protocol": "Protocol A",
                "dataset_split": "val",
                "calibrated_at_utc": "2026-12-01T00:00:00+00:00",
                "nominal_fpr_target": 0.01,
                "quantile_method": "linear",
                "categories": {},
            }),
            encoding="utf-8",
        )
        with pytest.raises(InvalidCalibrationDataError, match="non-empty"):
            CalibrationResult.load_json(empty_p)

        # 2. Missing category when require_all_approved=True
        partial_p = tmp_path / "partial.json"
        partial_p.write_text(
            json.dumps({
                "version": "1.0.0",
                "protocol": "Protocol A",
                "dataset_split": "val",
                "calibrated_at_utc": "2026-12-01T00:00:00+00:00",
                "nominal_fpr_target": 0.01,
                "quantile_method": "linear",
                "categories": {
                    "bottle": {
                        "threshold": 3.6,
                        "num_calibration_samples": 42,
                        "validation_exceedance_rate": 0.023,
                        "score_mean": 3.1,
                        "score_std": 0.2,
                        "score_min": 2.7,
                        "score_max": 3.7,
                    }
                },
            }),
            encoding="utf-8",
        )
        with pytest.raises(InvalidCalibrationDataError, match="missing approved categories"):
            CalibrationResult.load_json(partial_p, require_all_approved=True)

        # 3. Unknown category rejection
        unknown_p = tmp_path / "unknown.json"
        unknown_p.write_text(
            json.dumps({
                "protocol": "Protocol A",
                "dataset_split": "val",
                "calibrated_at_utc": "2026-12-01T00:00:00+00:00",
                "nominal_fpr_target": 0.01,
                "quantile_method": "linear",
                "categories": {
                    "wood": {
                        "threshold": 3.6,
                        "num_calibration_samples": 42,
                        "validation_exceedance_rate": 0.023,
                        "score_mean": 3.1,
                        "score_std": 0.2,
                        "score_min": 2.7,
                        "score_max": 3.7,
                    }
                },
            }),
            encoding="utf-8",
        )
        with pytest.raises(InvalidCalibrationDataError, match="unapproved category"):
            CalibrationResult.load_json(unknown_p)

        # 4. NaN, +Inf, -Inf thresholds rejected on load and CategoryThreshold construction
        for bad_val in [float("nan"), float("inf"), float("-inf")]:
            nan_p = tmp_path / "bad_thresh.json"
            nan_p.write_text(
                json.dumps({
                    "protocol": "Protocol A",
                    "dataset_split": "val",
                    "calibrated_at_utc": "2026-12-01T00:00:00+00:00",
                    "nominal_fpr_target": 0.01,
                    "quantile_method": "linear",
                    "categories": {
                        "bottle": {
                            "threshold": bad_val,
                            "num_calibration_samples": 42,
                            "validation_exceedance_rate": 0.023,
                            "score_mean": 3.1,
                            "score_std": 0.2,
                            "score_min": 2.7,
                            "score_max": 3.7,
                        }
                    },
                }),
                encoding="utf-8",
            )
            with pytest.raises(InvalidThresholdError, match="finite"):
                CalibrationResult.load_json(nan_p)

            with pytest.raises(InvalidThresholdError, match="finite"):
                CategoryThreshold(
                    category="bottle",
                    threshold=bad_val,
                    nominal_fpr_target=0.01,
                    quantile_method="linear",
                    num_calibration_samples=42,
                    score_min=2.5,
                    score_max=3.5,
                    score_mean=3.0,
                    score_std=0.2,
                    validation_exceedance_rate=0.02,
                    calibrated_at_utc="2026-12-01T00:00:00+00:00",
                )

        # 5. Empty PatchCoreDecisionPolicy rejection
        with pytest.raises(InvalidThresholdError, match="empty"):
            PatchCoreDecisionPolicy({})

    def test_service_rejects_random_backbone_and_checksum_mismatch(self, tmp_path: Path) -> None:
        """Verifies service blocks unpretrained fallback and SHA-256 mismatches."""
        # 1. Default allow_unpretrained_for_testing=False must reject pretrained=False models
        shared_ext = PatchCoreFeatureExtractor(pretrained=False, device="cpu")
        models = {}
        checksums = {}
        thresh_objs = {}
        for cat in APPROVED_CATEGORIES:
            m = PatchCoreModel(category=cat, feature_extractor=shared_ext, sampling_ratio=0.1)
            m.memory_bank.add(torch.randn(10, 384), category=cat)
            m._is_fitted = True
            models[cat] = m
            sha = f"sha_{cat}"
            checksums[cat] = sha
            thresh_objs[cat] = CategoryThreshold(
                category=cat,
                threshold=3.5,
                nominal_fpr_target=0.01,
                quantile_method="linear",
                num_calibration_samples=42,
                score_min=2.5,
                score_max=3.7,
                score_mean=3.1,
                score_std=0.2,
                validation_exceedance_rate=0.02,
                calibrated_at_utc="2026-12-01T00:00:00+00:00",
                model_artifact_sha256=sha,
            )
        calib = CalibrationResult(
            calibration_id="c1",
            calibrated_at_utc="2026-12-01T00:00:00+00:00",
            dataset_split="val",
            protocol="Protocol A",
            config=CalibrationConfig(),
            category_thresholds=thresh_objs,
        )

        with pytest.raises(PretrainedWeightsUnavailableError, match="random-weight fallback is prohibited"):
            PatchCoreInspectionService(
                models=models,
                calibration=calib,
                model_checksums=checksums,
                feature_extractor=shared_ext,
            )

        # 2. Checksum mismatch must raise ArtifactIntegrityError
        bad_checksums = dict(checksums)
        bad_checksums["tile"] = "0000_tampered_sha256"
        with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
            PatchCoreInspectionService(
                models=models,
                calibration=calib,
                model_checksums=bad_checksums,
                feature_extractor=shared_ext,
                allow_unpretrained_for_testing=True,
            )

        # 3. from_artifacts fails startup when pretrained ResNet18 checkpoint is unavailable
        missing_ckpt = tmp_path / "missing_resnet18.pth"
        import json
        model_paths = {}
        cal_cats = {}
        for cat in APPROVED_CATEGORIES:
            p = tmp_path / f"patchcore_{cat}.pt"
            models[cat].save(p)
            import hashlib
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            model_paths[cat] = p
            cal_cats[cat] = {
                "threshold": 3.5,
                "num_calibration_samples": 42,
                "validation_exceedance_rate": 0.023,
                "score_mean": 3.1,
                "score_std": 0.2,
                "score_min": 2.7,
                "score_max": 3.7,
                "model_artifact_sha256": sha,
            }
        cal_p = tmp_path / "calibrated_thresholds.json"
        cal_p.write_text(
            json.dumps({
                "version": "1.0.0",
                "protocol": "Protocol A",
                "dataset_split": "val",
                "calibrated_at_utc": "2026-12-01T00:00:00+00:00",
                "nominal_fpr_target": 0.01,
                "quantile_method": "linear",
                "categories": cal_cats,
            }),
            encoding="utf-8",
        )
        with pytest.raises(PretrainedWeightsUnavailableError):
            PatchCoreInspectionService.from_artifacts(
                model_paths=model_paths,
                calibration_path=cal_p,
                checkpoint_path=missing_ckpt,
            )

        # 4. Feature extractor explicitly uses weights_only=True and blocks unsafe checkpoint pickles
        class _MaliciousPayload:
            def __reduce__(self):
                return (eval, ("1 + 1",))

        evil_ckpt = tmp_path / "evil_resnet18.pth"
        torch.save({"malicious": _MaliciousPayload()}, evil_ckpt)
        with pytest.raises(PretrainedWeightsUnavailableError, match="Failed to load checkpoint"):
            PatchCoreFeatureExtractor(pretrained=True, checkpoint_path=evil_ckpt)

    def test_service_missing_and_corrupt_artifact_handling(self, tmp_path: Path) -> None:
        """Verifies from_artifacts fails safely on missing/corrupt models or missing categories."""
        missing_paths = {
            cat: tmp_path / f"nonexistent_{cat}.pt" for cat in APPROVED_CATEGORIES
        }
        with pytest.raises(FileNotFoundError, match="missing"):
            PatchCoreInspectionService.from_artifacts(
                model_paths=missing_paths,
                calibration_path=tmp_path / "calib.json",
            )

        # Missing category key in model_paths
        partial_paths = {"bottle": tmp_path / "b.pt"}
        (tmp_path / "b.pt").write_bytes(b"dummy")
        with pytest.raises(ServiceNotReadyError, match="missing model_paths"):
            PatchCoreInspectionService.from_artifacts(
                model_paths=partial_paths,
                calibration_path=tmp_path / "calib.json",
            )

    def test_service_routing_preprocessing_output_and_immutability(self, tmp_path: Path) -> None:
        """Verifies category routing, PIL/bytes/Path/Tensor inputs, structured output, and immutability."""
        import hashlib
        import io
        from PIL import Image

        service, models, checksums = self._build_synthetic_service(tmp_path)

        # Unknown category rejection
        dummy_img = Image.new("RGB", (300, 300), color=(128, 128, 128))
        with pytest.raises(InvalidCategoryError, match="Unknown category"):
            service.inspect(dummy_img, "wood")
        with pytest.raises(InvalidCategoryError, match="non-empty"):
            service.inspect(dummy_img, "")

        # Snapshot hashes of memory banks & extractor params before inference
        bank_hashes_before = {
            c: hashlib.sha256(models[c].memory_bank.embeddings.numpy().tobytes()).hexdigest()
            for c in APPROVED_CATEGORIES
        }
        ext_hash_before = hashlib.sha256(
            b"".join(p.detach().cpu().numpy().tobytes() for p in service.feature_extractor.parameters())
        ).hexdigest()

        # Run across PIL, PNG bytes, Path, and grayscale image
        buf = io.BytesIO()
        dummy_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()
        img_file = tmp_path / "sample.png"
        img_file.write_bytes(img_bytes)

        res_bottle = service.inspect(dummy_img, "bottle")
        res_metal = service.inspect(img_bytes, "metal_nut")
        res_tile = service.inspect(img_file, "tile")
        res_gray = service.inspect(Image.new("L", (256, 256), color=100), "bottle")

        # Validate structured output contract
        for cat, res in [("bottle", res_bottle), ("metal_nut", res_metal), ("tile", res_tile)]:
            assert isinstance(res, PatchCoreInspectionResult)
            assert res.category == cat
            assert isinstance(res.anomaly_score, float)
            assert res.threshold == pytest.approx({"bottle": 2.0, "metal_nut": 5.0, "tile": 8.0}[cat])
            assert res.is_anomaly is (res.anomaly_score > res.threshold)
            assert res.confidence_margin == pytest.approx(res.anomaly_score - res.threshold)
            assert tuple(res.heatmap.shape) == (256, 256)
            assert res.heatmap.dtype == torch.float32
            assert res.model_artifact_sha256 == checksums[cat]
            assert res.decision_policy == "CALIBRATED_NOMINAL_QUANTILE"
            assert "acceptance" in res.caveat.lower()
            assert res.statistical_caveat == res.caveat
            out_dict = res.to_dict(include_heatmap=False)
            assert "disposition" not in out_dict
            for forbidden in ("PASS", "REVIEW", "REJECT"):
                assert forbidden not in str(out_dict.values())

        # Routing verification: distinct memory bank offsets yield different anomaly scores across categories
        assert res_bottle.anomaly_score != res_metal.anomaly_score
        assert res_metal.anomaly_score != res_tile.anomaly_score
        assert res_gray.category == "bottle"

        # Determinism check
        res_bottle_2 = service.inspect(dummy_img, "bottle")
        assert res_bottle.anomaly_score == res_bottle_2.anomaly_score
        assert torch.equal(res_bottle.heatmap, res_bottle_2.heatmap)

        # Caller heatmap mutation must not affect subsequent calls or internal state
        res_bottle.heatmap.fill_(999.0)
        res_bottle_3 = service.inspect(dummy_img, "bottle")
        assert res_bottle_3.anomaly_score == res_bottle_2.anomaly_score
        assert torch.equal(res_bottle_3.heatmap, res_bottle_2.heatmap)

        # Invalid tensor rejection
        with pytest.raises(InvalidInputTensorError):
            service.inspect(torch.randn(2, 3, 256, 256), "bottle")

        # Verify model weights & memory banks untouched
        ext_hash_after = hashlib.sha256(
            b"".join(p.detach().cpu().numpy().tobytes() for p in service.feature_extractor.parameters())
        ).hexdigest()
        assert ext_hash_before == ext_hash_after
        for c in APPROVED_CATEGORIES:
            bh = hashlib.sha256(models[c].memory_bank.embeddings.numpy().tobytes()).hexdigest()
            assert bh == bank_hashes_before[c]

    def test_service_concurrent_readonly_inference_synthetic(self, tmp_path: Path) -> None:
        """Verifies thread-safe deterministic concurrent inspection across categories."""
        import concurrent.futures
        from PIL import Image

        service, _, _ = self._build_synthetic_service(tmp_path)
        inputs = {
            "bottle": Image.new("RGB", (256, 256), color=(10, 20, 30)),
            "metal_nut": Image.new("RGB", (256, 256), color=(120, 130, 140)),
            "tile": Image.new("RGB", (256, 256), color=(200, 210, 220)),
        }
        refs = {cat: service.inspect(img, cat) for cat, img in inputs.items()}

        def task(idx: int):
            cat = APPROVED_CATEGORIES[idx % len(APPROVED_CATEGORIES)]
            out = service.inspect(inputs[cat], cat)
            ref = refs[cat]
            return (
                out.category == cat,
                abs(out.anomaly_score - ref.anomaly_score),
                float((out.heatmap - ref.heatmap).abs().max().item()),
                out.is_anomaly == ref.is_anomaly,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(task, range(24)))

        assert all(r[0] and r[3] for r in results)
        assert max(r[1] for r in results) == 0.0
        assert max(r[2] for r in results) == 0.0

    def test_real_artifacts_service_integration_and_validation_images(self) -> None:
        """Isolated integration test loading actual saved artifacts and Protocol A validation images."""
        import concurrent.futures
        import json

        model_paths = PatchCoreInspectionService.DEFAULT_MODEL_PATHS
        thresh_path = Path("artifacts/models/patchcore/calibrated_thresholds.json")
        report_path = Path("artifacts/reports/patchcore_calibration_report.json")
        val_manifest_path = Path("data/splits/protocol_a_patchcore/val_manifest.json")
        dataset_root = Path("data/raw/mvtec_ad")

        # Load via calibrated_thresholds.json (Blocker 1 verification)
        service = PatchCoreInspectionService.from_artifacts(
            model_paths=model_paths,
            calibration_path=thresh_path,
            device="cpu",
        )
        # Also verify report JSON loads compatibly
        report_calib = CalibrationResult.load_json(report_path, require_all_approved=True)
        for cat in APPROVED_CATEGORIES:
            assert service.calibration.category_thresholds[cat].threshold == pytest.approx(
                report_calib.category_thresholds[cat].threshold
            )

        assert service.is_ready
        status = service.get_status()
        assert status["shared_feature_extractor"] is True
        assert status["is_pretrained"] is True
        assert status["weight_status"] == WeightStatus.PRETRAINED_CACHED.value

        # Run single-call inspect() on 1 normal validation image per category (ZERO test data)
        val_data = json.loads(val_manifest_path.read_text(encoding="utf-8"))
        assert val_data["split_name"] == "val"
        samples = {}
        for cat in APPROVED_CATEGORIES:
            rec = next(r for r in val_data["records"] if r["category"] == cat and not r["is_anomalous"])
            samples[cat] = dataset_root / rec["image_path"]

        refs = {}
        for cat in APPROVED_CATEGORIES:
            r1 = service.inspect(samples[cat], cat)
            r2 = service.inspect(samples[cat], cat)
            assert r1.category == cat
            assert r1.anomaly_score == r2.anomaly_score
            assert torch.equal(r1.heatmap, r2.heatmap)
            assert tuple(r1.heatmap.shape) == (256, 256)
            assert r1.model_artifact_sha256 == report_calib.category_thresholds[cat].model_artifact_sha256
            refs[cat] = r1

        # Concurrent multi-category check on real artifacts
        def worker(i: int):
            cat = APPROVED_CATEGORIES[i % len(APPROVED_CATEGORIES)]
            res = service.inspect(samples[cat], cat)
            ref = refs[cat]
            return (
                res.anomaly_score == ref.anomaly_score
                and torch.equal(res.heatmap, ref.heatmap)
                and res.is_anomaly == ref.is_anomaly
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(worker, range(12)))






