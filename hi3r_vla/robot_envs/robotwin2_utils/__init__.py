"""RoboTwin 2.0 simulator adapter. ``tasks`` and ``actions`` are numpy-only; ``RoboTwin2Env`` needs SAPIEN."""


def __getattr__(name):
    if name == "RoboTwin2Env":
        from .environments import RoboTwin2Env
        return RoboTwin2Env
    raise AttributeError(name)
