"""Game agents and simulation. Supports both an independent checkout and package imports."""

if "." in __package__:
    from ..framework import evaluation
    from ..framework.agent import Agent
    from ..framework.env import Environment
    from ..framework.framework import Framework, ModelConfig
    from ..framework.logger import Logger
    from ..max_score_solver import compute_max_score
    from ..util import safe_open, SafeOpenWrapper
else:
    from framework import evaluation
    from framework.agent import Agent
    from framework.env import Environment
    from framework.framework import Framework, ModelConfig
    from framework.logger import Logger
    from max_score_solver import compute_max_score
    from util import safe_open, SafeOpenWrapper

from .agent import MASAgent, SwarmAgent
from .framework import MASFramework, SwarmFramework
from .environment import MASEnvironment, SwarmEnvironment
from .logger import MASLogger, SwarmLogger
from . import mechanisms
from . import task

# Convenient to import directly from the package
__all__ = [
    'MASFramework',
    'MASAgent',
    'MASEnvironment',
    'MASLogger',
    'SwarmFramework',
    'SwarmAgent',
    'SwarmEnvironment',
    'SwarmLogger',
    'mechanisms',
    'task',
]
