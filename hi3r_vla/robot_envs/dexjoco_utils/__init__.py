"""DexJoCo simulator adapter. ``tasks`` and ``actions`` are numpy-only; ``DexJoCoEnv`` needs the dexjoco env."""


def __getattr__(name):
    if name == "DexJoCoEnv":
        from .environments import DexJoCoEnv
        return DexJoCoEnv
    raise AttributeError(name)
