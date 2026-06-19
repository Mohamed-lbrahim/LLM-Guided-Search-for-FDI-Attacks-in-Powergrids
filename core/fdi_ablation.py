"""Ablation-mode settings for LLM-agent experiments."""

from dataclasses import dataclass
from typing import Dict

from .fdi_config import MAX_REFINEMENTS


@dataclass(frozen=True)
class AblationSettings:
    name: str
    max_refinements: int
    use_knowledge_context: bool = True
    enforce_target_overlap: bool = True
    prompt_magnitude_variation: bool = True
    prompt_diversity: bool = True

    def metadata(self) -> Dict[str, object]:
        return {
            "ablation": self.name,
            "max_refinements": self.max_refinements,
            "kb_context_enabled": self.use_knowledge_context,
            "target_overlap_enabled": self.enforce_target_overlap,
            "prompt_magnitude_variation_enabled": self.prompt_magnitude_variation,
            "prompt_diversity_enabled": self.prompt_diversity,
        }


ABLATION_MODES: Dict[str, AblationSettings] = {
    "full": AblationSettings(
        name="full",
        max_refinements=MAX_REFINEMENTS,
    ),
    "one_shot": AblationSettings(
        name="one_shot",
        max_refinements=1,
    ),
    "zero_kb": AblationSettings(
        name="zero_kb",
        max_refinements=MAX_REFINEMENTS,
        use_knowledge_context=False,
    ),
    "no_constraints": AblationSettings(
        name="no_constraints",
        max_refinements=MAX_REFINEMENTS,
        enforce_target_overlap=False,
        prompt_magnitude_variation=False,
        prompt_diversity=False,
    ),
}


def get_ablation_settings(name: str) -> AblationSettings:
    try:
        return ABLATION_MODES[name]
    except KeyError as exc:
        valid = ", ".join(sorted(ABLATION_MODES))
        raise ValueError(f"Unknown ablation mode '{name}'. Valid modes: {valid}") from exc
