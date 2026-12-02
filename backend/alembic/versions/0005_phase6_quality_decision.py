"""Add Phase 6 quality decision, component severity fields, and decision audit log table

Revision ID: 0005_phase6_quality_decision
Revises: 0004_add_ml_analysis
Create Date: 2026-12-02 16:45:00.000000

"""
from alembic import op
import sqlalchemy as sa

revision = "0005_phase6_quality_decision"
down_revision = "0004_add_ml_analysis"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("inspections", sa.Column("severity_level", sa.String(length=30), nullable=True))
    op.add_column("inspections", sa.Column("severity_mode", sa.String(length=30), nullable=True))
    op.add_column("inspections", sa.Column("decision_config_version", sa.String(length=50), nullable=True))
    op.add_column("inspections", sa.Column("quality_decision", sa.JSON(), nullable=True))
    op.create_index(op.f("ix_inspections_severity_level"), "inspections", ["severity_level"], unique=False)

    op.add_column("defects", sa.Column("area_px", sa.Integer(), nullable=True))
    op.add_column("defects", sa.Column("area_percent", sa.Float(), nullable=True))
    op.add_column("defects", sa.Column("centroid", sa.JSON(), nullable=True))
    op.add_column("defects", sa.Column("is_border_touching", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("defects", sa.Column("severity_mode", sa.String(length=30), nullable=True))
    op.add_column("defects", sa.Column("severity_level", sa.String(length=30), nullable=True))

    op.create_table(
        "decision_audit_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("inspection_id", sa.Integer(), nullable=False),
        sa.Column("action", sa.String(length=50), nullable=False),
        sa.Column("previous_decision", sa.String(length=50), nullable=True),
        sa.Column("new_decision", sa.String(length=50), nullable=False),
        sa.Column("severity_score", sa.Float(), nullable=True),
        sa.Column("severity_level", sa.String(length=30), nullable=True),
        sa.Column("severity_mode", sa.String(length=30), nullable=True),
        sa.Column("config_version", sa.String(length=50), nullable=True),
        sa.Column("actor_type", sa.String(length=20), nullable=False),
        sa.Column("actor_user_id", sa.Integer(), nullable=True),
        sa.Column("actor_role", sa.String(length=50), nullable=True),
        sa.Column("comment", sa.String(length=1000), nullable=True),
        sa.Column("inputs_snapshot", sa.JSON(), nullable=True),
        sa.Column("outputs_snapshot", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["inspection_id"], ["inspections.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["actor_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_decision_audit_logs_inspection_id"), "decision_audit_logs", ["inspection_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_decision_audit_logs_inspection_id"), table_name="decision_audit_logs")
    op.drop_table("decision_audit_logs")

    op.drop_column("defects", "severity_level")
    op.drop_column("defects", "severity_mode")
    op.drop_column("defects", "is_border_touching")
    op.drop_column("defects", "centroid")
    op.drop_column("defects", "area_percent")
    op.drop_column("defects", "area_px")

    op.drop_index(op.f("ix_inspections_severity_level"), table_name="inspections")
    op.drop_column("inspections", "quality_decision")
    op.drop_column("inspections", "decision_config_version")
    op.drop_column("inspections", "severity_mode")
    op.drop_column("inspections", "severity_level")
