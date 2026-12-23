"""Model names used by the command line and the reports."""

from ltot.config import Settings
from ltot.models.base import RiskModel
from ltot.models.blend import BlendModel
from ltot.models.boosting import BoostedTreesModel
from ltot.models.linear import BagOfCodesModel, LogisticModel, SupplyBaseline

BASE_MODELS = ("supply", "logistic", "codes", "catboost", "gru")
SEPARATOR = "+"


def create_model(name: str, settings: Settings) -> RiskModel:
    """Create an unfitted model; ``a+b`` is an equal-weight blend of ``a`` and ``b``."""
    if SEPARATOR in name:
        return BlendModel([create_model(part, settings) for part in name.split(SEPARATOR)])
    seed = settings.evaluation.seed
    match name:
        case "supply":
            return SupplyBaseline()
        case "logistic":
            return LogisticModel()
        case "codes":
            return BagOfCodesModel()
        case "catboost":
            return BoostedTreesModel(settings.models.catboost, seed)
        case "gru":
            # Imported here so that scoring without a GRU does not need PyTorch.
            from ltot.models.recurrent import RecurrentModel

            return RecurrentModel(settings.models.sequence, seed)
    raise ValueError(f"unknown model {name!r}; choose from {', '.join(BASE_MODELS)}")
