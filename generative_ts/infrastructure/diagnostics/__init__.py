"""Runtime diagnostic artifact writers."""

from .matrices import record_matrix_failure, save_matrix_snapshot

__all__ = ["record_matrix_failure", "save_matrix_snapshot"]
