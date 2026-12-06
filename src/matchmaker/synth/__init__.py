"""虚拟用户生成器。"""

from matchmaker.synth.generator import (
    DEFAULT_SYNTH_PATH,
    POOLS_DIR,
    SYNTH_CONFIG_DIR,
    TRAIT_DIMS,
    describe_traits,
    generate_pool,
    generate_pool_with_traits,
    load_pool,
    load_text_bank,
    load_traits,
    save_pool,
    save_traits,
    trait_level,
    traits_path_for,
)

__all__ = [
    "DEFAULT_SYNTH_PATH", "POOLS_DIR", "SYNTH_CONFIG_DIR", "TRAIT_DIMS", "describe_traits", "generate_pool",
    "generate_pool_with_traits", "load_pool", "load_text_bank", "load_traits", "save_pool", "save_traits",
    "trait_level", "traits_path_for",
]
