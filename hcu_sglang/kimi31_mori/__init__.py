import os


def enabled() -> bool:
    return os.environ.get("K31_MORI_PLUGIN") == "1"


def register() -> None:
    if not enabled():
        return
    from hcu_sglang.kimi31_mori.plugin import register_hooks
    register_hooks()


def register_hooks() -> None:
    register()
