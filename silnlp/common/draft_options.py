import logging
from typing import Dict, List

from .environment import SilNlpEnv
from .posteditor import PosteditConfig
from .postprocessor import PostprocessConfig, PostprocessHandler

LOGGER = logging.getLogger(__name__)


class DraftVariant:
    def __init__(self, postedit_config: PosteditConfig, postprocess_config: PostprocessConfig) -> None:
        self.postedit_config = postedit_config
        self.postprocess_config = postprocess_config

    @classmethod
    def from_options(cls, options: dict, environment: SilNlpEnv) -> "DraftVariant":
        return cls(PosteditConfig(options), PostprocessConfig(options, environment))

    def is_base(self) -> bool:
        return self.postedit_config.is_base_config() and self.postprocess_config.is_base_config()

    def is_postprocess_only(self) -> bool:
        return self.postedit_config.is_base_config() and not self.postprocess_config.is_base_config()

    def is_posteditor_required(self) -> bool:
        return self.postedit_config.is_posteditor_required()

    def get_draft_suffix(self) -> str:
        return self.postedit_config.get_postedit_suffix() + self.postprocess_config.get_postprocess_suffix()

    def get_remarks(self) -> List[str]:
        paragraph_remark = self.postprocess_config.get_paragraph_marker_remark()
        return self.postedit_config.get_postedit_remarks() + ([paragraph_remark] if paragraph_remark else [])


class DraftOptions:
    def __init__(self, options: List[dict], environment: SilNlpEnv) -> None:
        self._variants = [DraftVariant.from_options(variant_options, environment) for variant_options in options]
        self._environment = environment

    @classmethod
    def from_translate_config(cls, translate_config: dict, environment: SilNlpEnv) -> "DraftOptions":
        if "options" in translate_config and "postprocess" in translate_config:
            raise ValueError("translate_config.yml has both 'options' and 'postprocess'. Merge them into 'options'.")
        if "postprocess" in translate_config:
            LOGGER.warning("The 'postprocess' key in translate_config.yml is deprecated. Rename it to 'options'.")
            return cls(translate_config["postprocess"] or [], environment)
        return cls(translate_config.get("options") or [], environment)

    def is_posteditor_required(self) -> bool:
        return any(variant.is_posteditor_required() for variant in self._variants)

    def create_handler_for_postprocess_only_variants(self) -> PostprocessHandler:
        postprocess_configs = [
            variant.postprocess_config for variant in self._variants if variant.is_postprocess_only()
        ]
        return PostprocessHandler(postprocess_configs, include_base=False, environment=self._environment)

    def postedit_groups(self) -> Dict[PosteditConfig, PostprocessHandler]:
        # Variants that share their postediting share one postediting run
        # The group without postediting always exists, because it writes the base draft
        postprocess_configs: Dict[PosteditConfig, List[PostprocessConfig]] = {PosteditConfig({}): []}
        for variant in self._variants:
            if not variant.is_base():
                postprocess_configs.setdefault(variant.postedit_config, []).append(variant.postprocess_config)

        return {
            postedit_config: PostprocessHandler(
                configs, include_base=postedit_config.is_base_config(), environment=self._environment
            )
            for postedit_config, configs in postprocess_configs.items()
        }
