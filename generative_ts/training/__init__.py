__all__ = [
    "train_model",
    "train_gp",
    "train_gp_add",
    "train_gp_rq",
    "train_gp_hyperparams",
    "train_gp_add_hyperparams",
    "train_gp_rq_hyperparams",
]


def __getattr__(name):
    if name == "train_model":
        from .pretrain.run import train_model

        return train_model
    if name in {"train_gp", "train_gp_add", "train_gp_rq"}:
        from .pretrain import loops

        return getattr(loops, name)
    if name == "train_gp_hyperparams":
        from .gp_hyper.gp import train_gp_hyperparams

        return train_gp_hyperparams
    if name == "train_gp_add_hyperparams":
        from .gp_hyper.gp_add import train_gp_add_hyperparams

        return train_gp_add_hyperparams
    if name == "train_gp_rq_hyperparams":
        from .gp_hyper.gp_rq import train_gp_rq_hyperparams

        return train_gp_rq_hyperparams
    raise AttributeError(name)

__all__ = ["train_model", "train_gp", "train_gp_add", "train_gp_hyperparams", "train_gp_add_hyperparams"]
