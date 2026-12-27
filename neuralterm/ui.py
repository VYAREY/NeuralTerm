"""Public dashboard factories for ML training loops."""
from typing import Any
from .training import TrainingDashboard

dashboard = TrainingDashboard


def terminal(*, epochs: int, batches: int, **options: Any) -> TrainingDashboard:
    """Open a lightweight Unicode dashboard. No graphical dependencies required."""
    return dashboard(epochs=epochs, batches=batches, renderer="terminal", **options)


def graphics(*, epochs: int, batches: int, **options: Any) -> TrainingDashboard:
    """Open a separate Tk window. Fall back to the terminal on headless hosts."""
    return dashboard(epochs=epochs, batches=batches, renderer="graphics", **options)
