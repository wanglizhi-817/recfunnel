"""Cross-stage loss attribution and repair for industrial recommender funnels."""

from .attribution import diagnose_funnel
from .model import DistilledLinearRanker

__all__ = ["diagnose_funnel", "DistilledLinearRanker"]
__version__ = "0.2.0"
