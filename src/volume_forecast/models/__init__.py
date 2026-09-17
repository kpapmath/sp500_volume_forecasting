"""The model ladder, M0 through M4. Re-exports the two base classes."""

from volume_forecast.models.base import Forecaster, LogTargetForecaster

__all__ = ["Forecaster", "LogTargetForecaster"]
