"""Terrain vocabulary: natural-language prompts + traversability priors."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import yaml


@dataclass
class TerrainClass:
    name: str
    prompt: str
    cost: float  # semantic traversability cost prior in [0,1]
    color: tuple[int, int, int] = (128, 128, 128)
    detect: bool = False  # also send to Grounding DINO as an object-style prompt
    compliance: float = 0.0  # 0 rigid .. 1 fully deformable (discounts geometric cost)


@dataclass
class TerrainVocabulary:
    classes: list[TerrainClass] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str) -> "TerrainVocabulary":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls([TerrainClass(**c) for c in d["classes"]])

    @property
    def names(self):
        return [c.name for c in self.classes]

    @property
    def prompts(self):
        return [c.prompt for c in self.classes]

    @property
    def costs(self) -> np.ndarray:
        return np.array([c.cost for c in self.classes])

    @property
    def compliance(self) -> np.ndarray:
        return np.array([c.compliance for c in self.classes])

    @property
    def palette(self) -> np.ndarray:
        return np.array([c.color for c in self.classes], np.uint8)

    @property
    def detection_prompts(self):
        return [(i, c.prompt) for i, c in enumerate(self.classes) if c.detect]

    def index(self, name: str) -> int:
        return self.names.index(name)
