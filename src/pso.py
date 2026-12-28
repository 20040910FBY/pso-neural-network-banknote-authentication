from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PSOConfig


@dataclass
class Particle:
    """Store one particle's position, velocity, personal best and informants."""
    position: np.ndarray              # current parameter vector (weights/biases/genes)
    velocity: np.ndarray              # current velocity vector
    fitness: float = -np.inf          # primary = accuracy (higher is better)
    secondary: float = np.inf         # secondary = MSE (lower is better; tie-break only)
    pbest: np.ndarray | None = None   # best position this particle has seen
    pbest_fitness: float = -np.inf    # accuracy at pbest
    pbest_secondary: float = np.inf   # MSE at pbest
    informants: np.ndarray | None = None  # indices it learns from (includes itself)
    new_velocity: np.ndarray | None = None  # next velocity, stored before moving


class PSO:
    """Run Algorithm 39 (PSO) to maximise a fitness function.

    fitness_fn(x) returns (primary, secondary): accuracy (higher is better)
    and MSE (lower is better; only breaks exact ties).
    """

    def __init__(
        self,
        config: PSOConfig,
        dimensions: int,
        lower: np.ndarray | float | None = None,
        upper: np.ndarray | float | None = None,
        init_lower: np.ndarray | float | None = None,
        init_upper: np.ndarray | float | None = None,
    ) -> None:
        config.validate()
        self.cfg = config
        self.dimensions = int(dimensions)
        if self.dimensions < 1:
            raise ValueError("dimensions must be positive")

        def _vec(value, default):
            if value is None:
                value = default
            return np.broadcast_to(np.asarray(value, dtype=np.float64), (self.dimensions,)).copy()

        self.lower = _vec(lower, config.x_min)
        self.upper = _vec(upper, config.x_max)
        self.init_lower = _vec(init_lower, self.lower)
        self.init_upper = _vec(init_upper, self.upper)
        if np.any(self.lower >= self.upper):
            raise ValueError("every lower bound must be below its upper bound")
        if np.any(self.init_lower < self.lower) or np.any(self.init_upper > self.upper):
            raise ValueError("initialisation bounds must lie inside position bounds")

        self.rng = np.random.default_rng(config.seed)
        self.particles: list[Particle] = []
        self.gbest_position: np.ndarray | None = None
        self.gbest_score: tuple[float, float] | None = None
        self.history: list[float] = []
        self.eval_history: list[int] = []
        self.evaluations = 0
        self.violations = 0
        self._reset()

    def _reset(self) -> None:
        """Create the initial swarm and clear the run state."""
        # Algorithm 39, line 1: swarmsize
        # Algorithm 39, line 2: alpha = inertia
        # Algorithm 39, line 3: beta = personal-best weight
        # Algorithm 39, line 4: gamma = informants-best weight
        # Algorithm 39, line 5: delta = global-best weight
        # Algorithm 39, line 6: epsilon = step size
        cfg = self.cfg

        # Algorithm 39, line 7: P = {}
        self.particles = []
        v_init = cfg.v_init_fraction * (self.upper - self.lower)
        # Algorithm 39, line 8: for swarmsize times
        for _ in range(cfg.swarm_size):
            # Algorithm 39, line 9: random x and random v
            position = self.rng.uniform(self.init_lower, self.init_upper)
            velocity = self.rng.uniform(-v_init, v_init)
            self.particles.append(
                Particle(position=position, velocity=velocity, pbest=position.copy())
            )
        # Algorithm 39, line 10: Best = empty
        self.gbest_position = None
        self.gbest_score = None
        self.history = []
        self.eval_history = []
        self.evaluations = 0
        self.violations = 0
        self._assign_informants()

    def _assign_informants(self) -> None:
        """Pick k-1 other particles; always include self."""
        n = self.cfg.swarm_size
        k = max(1, min(self.cfg.n_informants, n))
        for i, particle in enumerate(self.particles):
            others = np.concatenate((np.arange(0, i), np.arange(i + 1, n))).astype(np.int64)
            n_other = k - 1
            if n_other > 0:
                chosen = self.rng.choice(others, size=n_other, replace=False)
            else:
                chosen = np.empty(0, dtype=np.int64)
            particle.informants = np.concatenate(([i], chosen)).astype(np.int64)

    @staticmethod
    def _better(a: tuple[float, float] | None, b: tuple[float, float] | None) -> bool:
        """Maximise primary; on a tie, minimise secondary."""
        if b is None:
            return True
        if a is None:
            return False
        if a[0] > b[0]:
            return True
        if a[0] < b[0]:
            return False
        return a[1] < b[1]

    def _best_informant_position(self, particle: Particle) -> np.ndarray:
        """Return the pbest of the best informant (x+)."""
        assert particle.informants is not None
        best = self.particles[int(particle.informants[0])]
        best_score = (best.pbest_fitness, best.pbest_secondary)
        for idx in particle.informants[1:]:
            candidate = self.particles[int(idx)]
            score = (candidate.pbest_fitness, candidate.pbest_secondary)
            if self._better(score, best_score):
                best, best_score = candidate, score
        return best.pbest.copy()

    def _apply_boundary(self, particle: Particle, old_position: np.ndarray) -> None:
        """Apply the selected boundary rule to one particle."""
        out = (particle.position < self.lower) | (particle.position > self.upper)
        n_out = int(out.sum())
        self.violations += n_out
        if n_out == 0:
            return
        mode = self.cfg.boundary
        if mode == "clamp":
            # Clip to the wall; kill the outward velocity.
            particle.position = np.clip(particle.position, self.lower, self.upper)
            particle.velocity[out] = 0.0
        elif mode == "reject":
            # Discard the move in the violated dimensions.
            particle.position[out] = old_position[out]
            particle.velocity[out] = 0.0
        elif mode == "reflect":
            # Mirror around the wall: x' = 2*wall - x; reverse velocity.
            low = out & (particle.position < self.lower)
            high = out & (particle.position > self.upper)
            particle.position[low] = 2.0 * self.lower[low] - particle.position[low]
            particle.position[high] = 2.0 * self.upper[high] - particle.position[high]
            particle.velocity[out] *= -1.0
            # A huge step can reflect past the far wall; clamp it.
            particle.position = np.clip(particle.position, self.lower, self.upper)
        elif mode == "reset":
            # Random point inside the bounds.
            particle.position[out] = self.rng.uniform(self.lower[out], self.upper[out])
            particle.velocity[out] = 0.0
        else:
            raise ValueError(f"unknown boundary mode: {mode}")

    def run(self, fitness_fn, rng=None) -> tuple[np.ndarray, tuple[float, float], np.ndarray]:
        """Run the PSO loop; return (best position, best score, history)."""
        cfg = self.cfg
        # Re-seed so the run is reproducible even if the object was inspected
        # before. rng is an optional test hook.
        self.rng = rng if rng is not None else np.random.default_rng(cfg.seed)
        self._reset()
        # Algorithm 39, line 11: repeat
        for _ in range(cfg.iterations):
            # Algorithm 39, line 12: for each particle
            for particle in self.particles:
                # Algorithm 39, line 13: AssessFitness(x)
                score = tuple(float(v) for v in fitness_fn(particle.position))
                particle.fitness, particle.secondary = score[0], score[1]
                self.evaluations += 1
                # pbest must be current before x+ is computed.
                if self._better(score, (particle.pbest_fitness, particle.pbest_secondary)):
                    particle.pbest = particle.position.copy()
                    particle.pbest_fitness, particle.pbest_secondary = score
                # Algorithm 39, line 14: if Best = empty or x is better
                # Algorithm 39, line 15: Best = x
                if self._better(score, self.gbest_score):
                    self.gbest_position = particle.position.copy()
                    self.gbest_score = score

            assert self.gbest_score is not None
            self.history.append(self.gbest_score[0])
            self.eval_history.append(self.evaluations)

            # "fixed" keeps the groups from the start; "resample" redraws them.
            if cfg.informant_mode == "resample":
                self._assign_informants()

            # Algorithm 39, line 16: for each particle
            for particle in self.particles:
                # Algorithm 39, line 17: x* = pbest
                x_star = particle.pbest
                # Algorithm 39, line 18: x+ = best informant (includes x)
                x_plus = self._best_informant_position(particle)
                # Algorithm 39, line 19: x! = global best
                assert self.gbest_position is not None
                x_bang = self.gbest_position
                # Algorithm 39, line 20: for each dimension
                # Algorithm 39, line 21: b ~ U(0, beta)
                # Algorithm 39, line 22: c ~ U(0, gamma)
                # Algorithm 39, line 23: d ~ U(0, delta)
                # Independent draw per dimension (not one scalar per particle).
                b = self.rng.uniform(0.0, cfg.beta, size=self.dimensions)
                c = self.rng.uniform(0.0, cfg.gamma, size=self.dimensions)
                d = self.rng.uniform(0.0, cfg.delta, size=self.dimensions)
                # Algorithm 39, line 24:
                # v = alpha*v + b*(pbest-x) + c*(xplus-x) + d*(gbest-x)
                new_v = (
                    cfg.alpha * particle.velocity
                    + b * (x_star - particle.position)
                    + c * (x_plus - particle.position)
                    + d * (x_bang - particle.position)
                )
                # Optional extra, not in Algorithm 39; off in the main study.
                if cfg.v_max is not None:
                    new_v = np.clip(new_v, -cfg.v_max, cfg.v_max)
                particle.new_velocity = new_v

            # Algorithm 39, line 25: for each particle
            for particle in self.particles:
                old = particle.position.copy()
                # Algorithm 39, line 26: x = x + epsilon*v
                assert particle.new_velocity is not None
                particle.velocity = particle.new_velocity
                particle.position = particle.position + cfg.epsilon * particle.velocity
                self._apply_boundary(particle, old)

        # Algorithm 39, line 27: until the budget runs out (no early stop).
        assert self.gbest_position is not None and self.gbest_score is not None
        # Algorithm 39, line 28: return Best
        return self.gbest_position.copy(), self.gbest_score, np.asarray(self.history, dtype=np.float64)

    @property
    def violation_rate(self) -> float:
        """Fraction of updated coordinates that left the bounds."""
        denom = self.cfg.swarm_size * self.cfg.iterations * self.dimensions
        return float(self.violations / denom) if denom else 0.0

    def expected_evaluations(self) -> int:
        """Return N * T."""
        return self.cfg.swarm_size * self.cfg.iterations
