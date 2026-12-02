"""Add model_id to terminology and data_training embeddings for dimensional safety.

Existing vectors are retained. Downgrade drops the nullable columns without data loss.
"""

import sqlalchemy as sa

from alembic import op

revision = "7443a5bc1fdc"
down_revision = "c9d27f06a318"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "terminology",
        sa.Column("model_id", sa.Text(), nullable=True),
    )
    op.add_column(
        "data_training",
        sa.Column("model_id", sa.Text(), nullable=True),
    )


def downgrade():
    op.drop_column("data_training", "model_id")
    op.drop_column("terminology", "model_id")
