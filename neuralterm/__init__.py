"""NeuralTerm: programmable, composable terminal graphics."""
from .core import Frame, Palette, PixelCanvas, PALETTES, stack, beside
from .widgets import (ProgressBar, BatchMatrix, Spinner, Chart, ActivationMap,
                      PROGRESS_STYLES, BATCH_STYLES, SPINNER_STYLES, CHART_STYLES, FIELD_STYLES)
from .live import Live
from .training import TrainingDashboard

from . import ui
from .ui import dashboard, terminal, graphics

__version__ = '0.5.0'
__all__ = ['ui', 'dashboard', 'terminal', 'graphics', 'TrainingDashboard','Frame','Palette','PixelCanvas','PALETTES','stack','beside','ProgressBar',
           'BatchMatrix','Spinner','Chart','ActivationMap','Live','PROGRESS_STYLES',
           'BATCH_STYLES','SPINNER_STYLES','CHART_STYLES','FIELD_STYLES']
