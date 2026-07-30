"""Synthetic dataset construction with explicitly instantiated process assumptions."""

__all__ = ["generate_dataset"]


def __getattr__(name):
    if name == "generate_dataset":
        from .generated_time_series import generate_dataset

        return generate_dataset
    raise AttributeError(name)
