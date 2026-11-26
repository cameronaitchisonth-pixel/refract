"""Adapters for models that transformers cannot load (vendor reference code)."""

# adapter name -> model_type values it serves (config.json "model_type" or the text sub-config's)
ADAPTERS: dict[str, tuple[str, ...]] = {
    "deepseek_v4": ("deepseek_v41", "deepseek_v41_text", "deepseek_v4_ref"),
}
