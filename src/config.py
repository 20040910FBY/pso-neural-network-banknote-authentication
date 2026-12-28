from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "data_banknote_authentication.txt"
RESULTS_DIR = ROOT / "results"
HISTORY_DIR = RESULTS_DIR / "history"
FIGURES_DIR = ROOT / "report" / "figures"

SPLIT_SEED = 2026          # train/test split
INNER_SPLIT_SEED = 2027    # fit/validation split
TEST_FRACTION = 0.30
VAL_FRACTION = 0.30        # 30% of the 70% training portion


@dataclass
class ANNConfig:
    """Settings for building the MLP: hidden widths, activations, logistic output."""

    hidden_layers: list[int] = field(default_factory=lambda: [8])
    hidden_activations: list[str] = field(default_factory=lambda: ["tanh"])
    output_activation: str = "logistic"
    activation_encoding: bool = False

    @property
    def layer_sizes(self) -> list[int]:
        # 4 inputs, hidden layers, 1 logistic output.
        return [4] + list(self.hidden_layers) + [1]

    def validate(self) -> None:
        if len(self.hidden_layers) != len(self.hidden_activations):
            raise ValueError(
                "hidden_layers and hidden_activations must have the same length"
            )
        if self.output_activation != "logistic":
            raise ValueError("output_activation must be 'logistic' for binary 0/1")
        for name in self.hidden_activations:
            if name not in {"logistic", "relu", "tanh"}:
                raise ValueError(f"unknown activation: {name}")


@dataclass
class PSOConfig:
    """Algorithm 39 parameters, bounds and initialisation (Clerc & Kennedy values)."""
    alpha: float = 0.729        # line 2: velocity retained
    beta: float = 1.49445       # line 3: personal-best weight
    gamma: float = 1.49445      # line 4: informants-best weight
    delta: float = 0.0          # line 5: global-best weight
    epsilon: float = 1.0        # line 6: step size
    swarm_size: int = 25        # line 1
    iterations: int = 20        # budget = swarm_size * iterations
    n_informants: int = 5       # includes the particle itself (line 18)
    informant_mode: str = "fixed"   # fixed at start, or resample each iteration
    boundary: str = "clamp"     # clamp / reject / reflect / reset
    x_min: float = -5.0
    x_max: float = 5.0
    init_kind: str = "uniform"  # uniform / xavier
    init_bound: float = 1.0     # used when init_kind == "uniform"
    v_init_fraction: float = 0.1
    v_max: Optional[float] = None   # None = no velocity clamp
    seed: int = 0

    @property
    def dimensions_budget(self) -> int:
        # N * T fitness evaluations.
        return self.swarm_size * self.iterations

    def validate(self) -> None:
        if self.boundary not in {"clamp", "reject", "reflect", "reset"}:
            raise ValueError(f"unknown boundary: {self.boundary}")
        if self.informant_mode not in {"fixed", "resample"}:
            raise ValueError(f"unknown informant_mode: {self.informant_mode}")
        if self.init_kind not in {"uniform", "xavier"}:
            raise ValueError(f"unknown init_kind: {self.init_kind}")
        if not (1 <= self.n_informants <= self.swarm_size):
            raise ValueError("n_informants must be in [1, swarm_size]")
        if self.swarm_size < 1 or self.iterations < 1:
            raise ValueError("swarm_size and iterations must be positive")


@dataclass
class RunSpec:
    """Settings for one experimental run: id, level, ANN/PSO and standardisation."""

    exp_id: str
    level: str
    ann: ANNConfig = field(default_factory=ANNConfig)
    pso: PSOConfig = field(default_factory=PSOConfig)
    standardise: bool = True
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "RunSpec":
        ann = ANNConfig(**d["ann"])
        pso = PSOConfig(**d["pso"])
        return RunSpec(
            exp_id=d["exp_id"],
            level=d["level"],
            ann=ann,
            pso=pso,
            standardise=d.get("standardise", True),
            notes=d.get("notes", ""),
        )

    def validate(self) -> None:
        self.ann.validate()
        self.pso.validate()


def baseline_spec() -> RunSpec:
    """Return the baseline RunSpec."""
    return RunSpec(
        exp_id="baseline",
        level="baseline",
        ann=ANNConfig(hidden_layers=[8], hidden_activations=["tanh"]),
        pso=PSOConfig(),
        standardise=True,
    )
