"""Add ML analysis and optional ground truth columns

Revision ID: 0004_add_ml_analysis
Revises: 0003_image_proc_quality
Create Date: 2026-11-26 19:05:00.000000

"""
from alembic import op
import sqlalchemy as sa

revision = "0004_add_ml_analysis"
down_revision = "0003_image_proc_quality"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("inspections", sa.Column("ground_truth_label", sa.String(length=50), nullable=True))
    op.add_column("inspections", sa.Column("ground_truth_defect_type", sa.String(length=100), nullable=True))
    op.add_column("inspections", sa.Column("ml_analysis", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("inspections", "ml_analysis")
    op.drop_column("inspections", "ground_truth_defect_type")
    op.drop_column("inspections", "ground_truth_label")
