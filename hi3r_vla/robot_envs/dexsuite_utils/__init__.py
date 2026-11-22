"""DexSuite simulator adapter. ``tasks`` and ``actions`` are numpy-only; ``DexSuiteEnv`` needs the dexsuite env."""


def __getattr__(name):
    if name == "DexSuiteEnv":
        from .environments import DexSuiteEnv
        return DexSuiteEnv
    raise AttributeError(name)
