"""Initial Phase 5D inspection, model execution, QC decision, and artifact metadata schema.

Revision ID: 001_initial_schema
Revises:
Create Date: 2026-12-05
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=None), "postgresql")

    op.create_table(
        "inspections",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("execution_mode", sa.String(length=16), nullable=False),
        sa.Column("lifecycle_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("original_filename", sa.String(length=255), nullable=True),
        sa.Column("original_content_type", sa.String(length=64), nullable=True),
        sa.Column("original_size_bytes", sa.Integer(), nullable=True),
        sa.Column("original_image_sha256", sa.String(length=64), nullable=True),
        sa.Column("image_width", sa.Integer(), nullable=True),
        sa.Column("image_height", sa.Integer(), nullable=True),
        sa.Column("processed_width", sa.Integer(), nullable=True),
        sa.Column("processed_height", sa.Integer(), nullable=True),
        sa.Column("total_duration_ms", sa.Float(), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "category IN ('bottle', 'metal_nut', 'tile')",
            name="ck_inspections_valid_category",
        ),
        sa.CheckConstraint(
            "execution_mode IN ('patchcore', 'unet', 'dual')",
            name="ck_inspections_valid_execution_mode",
        ),
        sa.CheckConstraint(
            "lifecycle_status IN ('PENDING', 'PROCESSING', 'COMPLETED', 'PARTIAL_FAILURE', 'FAILED')",
            name="ck_inspections_valid_lifecycle_status",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_inspections"),
    )
    op.create_index("ix_inspections_category", "inspections", ["category"], unique=False)
    op.create_index(
        "ix_inspections_lifecycle_status", "inspections", ["lifecycle_status"], unique=False
    )
    op.create_index("ix_inspections_created_at", "inspections", ["created_at"], unique=False)
    op.create_index(
        "ix_inspections_original_image_sha256",
        "inspections",
        ["original_image_sha256"],
        unique=False,
    )
    op.create_index(
        "ix_inspections_category_status_created",
        "inspections",
        ["category", "lifecycle_status", "created_at"],
        unique=False,
    )

    op.create_table(
        "model_executions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("inspection_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("model_type", sa.String(length=32), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=True),
        sa.Column("model_protocol", sa.String(length=64), nullable=True),
        sa.Column("calibration_protocol", sa.String(length=64), nullable=True),
        sa.Column("execution_status", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("score_space", sa.String(length=64), nullable=True),
        sa.Column("raw_anomaly_score", sa.Float(), nullable=True),
        sa.Column("calibrated_threshold", sa.Float(), nullable=True),
        sa.Column("is_anomaly", sa.Boolean(), nullable=True),
        sa.Column("has_defect_pixels", sa.Boolean(), nullable=True),
        sa.Column("component_count", sa.Integer(), nullable=True),
        sa.Column("predicted_defect_pixels", sa.Integer(), nullable=True),
        sa.Column("predicted_defect_area_pct", sa.Float(), nullable=True),
        sa.Column("max_probability", sa.Float(), nullable=True),
        sa.Column("mean_probability", sa.Float(), nullable=True),
        sa.Column("components_summary", json_type, nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "category IN ('bottle', 'metal_nut', 'tile')",
            name="ck_model_executions_valid_category",
        ),
        sa.CheckConstraint(
            "model_type IN ('patchcore', 'unet')",
            name="ck_model_executions_valid_model_type",
        ),
        sa.CheckConstraint(
            "execution_status IN ('SUCCEEDED', 'FAILED')",
            name="ck_model_executions_valid_execution_status",
        ),
        sa.ForeignKeyConstraint(
            ["inspection_id"],
            ["inspections.id"],
            name="fk_model_executions_inspection_id_inspections",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_executions"),
        sa.UniqueConstraint(
            "inspection_id", "model_type", name="uq_model_exec_inspection_type"
        ),
    )
    op.create_index(
        "ix_model_executions_inspection_id",
        "model_executions",
        ["inspection_id"],
        unique=False,
    )
    op.create_index(
        "ix_model_executions_model_type",
        "model_executions",
        ["model_type"],
        unique=False,
    )

    op.create_table(
        "qc_decisions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("inspection_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("disposition", sa.String(length=24), nullable=False),
        sa.Column("operational_status", sa.String(length=32), nullable=False),
        sa.Column("model_agreement", sa.String(length=32), nullable=False),
        sa.Column("policy_version", sa.String(length=64), nullable=False),
        sa.Column("policy_configured", sa.Boolean(), nullable=False),
        sa.Column("approval_status", sa.String(length=64), nullable=False),
        sa.Column("reason_codes", json_type, nullable=False),
        sa.Column("evaluated_rule_ids", json_type, nullable=False),
        sa.Column("triggered_rule_ids", json_type, nullable=False),
        sa.Column("skipped_rule_ids", json_type, nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("warnings", json_type, nullable=False),
        sa.Column("evidence_summary", json_type, nullable=False),
        sa.Column("model_identities", json_type, nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "category IN ('bottle', 'metal_nut', 'tile')",
            name="ck_qc_decisions_valid_category",
        ),
        sa.CheckConstraint(
            "disposition IN ('PASS', 'REVIEW', 'REWORK', 'REJECT', 'UNDECIDED')",
            name="ck_qc_decisions_valid_disposition",
        ),
        sa.CheckConstraint(
            "operational_status IN ('DECISION_PRODUCED', 'POLICY_UNCONFIGURED', 'MODEL_UNAVAILABLE', 'DEGRADED_UNDECIDED', 'ERROR')",
            name="ck_qc_decisions_valid_operational_status",
        ),
        sa.ForeignKeyConstraint(
            ["inspection_id"],
            ["inspections.id"],
            name="fk_qc_decisions_inspection_id_inspections",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_qc_decisions"),
    )
    op.create_index("ix_qc_decisions_inspection_id", "qc_decisions", ["inspection_id"], unique=False)
    op.create_index("ix_qc_decisions_category", "qc_decisions", ["category"], unique=False)
    op.create_index("ix_qc_decisions_disposition", "qc_decisions", ["disposition"], unique=False)
    op.create_index("ix_qc_decisions_decided_at", "qc_decisions", ["decided_at"], unique=False)
    op.create_index(
        "ix_qc_decisions_inspection_decided",
        "qc_decisions",
        ["inspection_id", "decided_at"],
        unique=False,
    )

    op.create_table(
        "artifact_metadata",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("inspection_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("artifact_type", sa.String(length=48), nullable=False),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "artifact_type IN ('original_image', 'patchcore_heatmap', 'unet_probability_map', "
            "'unet_binary_mask', 'unet_bbox_overlay', 'composite_visualization')",
            name="ck_artifact_metadata_valid_artifact_type",
        ),
        sa.CheckConstraint("size_bytes >= 0", name="ck_artifact_metadata_non_negative_size_bytes"),
        sa.ForeignKeyConstraint(
            ["inspection_id"],
            ["inspections.id"],
            name="fk_artifact_metadata_inspection_id_inspections",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_artifact_metadata"),
        sa.UniqueConstraint("storage_key", name="uq_artifact_metadata_storage_key"),
        sa.UniqueConstraint(
            "inspection_id", "artifact_type", name="uq_artifact_inspection_type"
        ),
    )
    op.create_index(
        "ix_artifact_metadata_inspection_id",
        "artifact_metadata",
        ["inspection_id"],
        unique=False,
    )
    op.create_index(
        "ix_artifact_metadata_artifact_type",
        "artifact_metadata",
        ["artifact_type"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("artifact_metadata")
    op.drop_table("qc_decisions")
    op.drop_table("model_executions")
    op.drop_table("inspections")
