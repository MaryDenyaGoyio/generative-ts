"""Boundary for third-party research implementations.

The vendored repositories are intentionally not Python package dependencies:
several of them rely on top-level imports such as ``lib`` or ``models``.
Project code must activate those import roots through
``require_external_repository`` instead of modifying ``sys.path`` itself.
"""

from .repositories import ExternalRepositoryError, require_external_repository

__all__ = ["ExternalRepositoryError", "require_external_repository"]
