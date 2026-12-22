from typing import Literal, get_args

LrpMode = Literal[
    "none",
    "rlens",
    "r+mhc",
    "all-c4+mhc",
    "r+moe",
    "r+moe-noshared",
    "r+loop",
    "r+loop-noid",
    "r+loop-vn",
]
LRP_MODES: tuple[LrpMode, ...] = get_args(LrpMode)
