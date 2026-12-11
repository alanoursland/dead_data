"""dead_data: Row-column collapse diagnostics and Dead-Row Hinge rescue."""

from .metrics import ActivationAudit, RollingActivationTracker, audit_dead_data
from .rescue import dead_row_hinge_loss, repivot_dead_columns_to_dead_rows

__all__ = [
    "ActivationAudit",
    "RollingActivationTracker",
    "audit_dead_data",
    "dead_row_hinge_loss",
    "repivot_dead_columns_to_dead_rows",
]
