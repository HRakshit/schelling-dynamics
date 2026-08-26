"""
Pancs & Vriend (2007) -- 2D best-response simulation.

This version uses a 12 x 12 board with exactly 50 H agents, 50 M agents,
and 44 empty cells. It averages 1,000 independent runs per utility regime,
prints a live progress bar, saves and displays trajectory graphs, and prints
a data-driven text interpretation.

Dependencies: standard library plus numpy and matplotlib.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------

BOARD_SIZE = 12
N_H = 50
N_M = 50
N_RUNS = 1000                 # independent experiments per utility regime
MAX_STEPS = 1200              # best-response selections within each experiment
SAMPLE_EVERY = 20
SEED = 123

EMPTY, H, M = 0, 1, 2
REGIMES = ("flat", "p100")


# ---------------------------------------------------------------------------
# Board primitives
# ---------------------------------------------------------------------------

def moore_neighbors(r: int, c: int, n: int):
    """Yield valid Moore-neighborhood coordinates around a cell."""
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                yield nr, nc


def utility(x: float | None, regime: str) -> float:
    """Utility as a function of percentage unlike neighbors.

    ``flat`` gives utility 1 through 50% unlike neighbors and 0 above it.
    ``p100`` peaks at a 50-50 neighborhood without a discontinuous cutoff.
    """
    if x is None:
        return -np.inf
    if regime == "flat":
        return 1.0 if x <= 50 else 0.0
    if regime == "p100":
        return x if x <= 50 else (100 - x)
    raise ValueError(f"Unknown regime: {regime}")


@dataclass
class Board:
    n: int
    grid: np.ndarray | None = field(default=None)

    def __post_init__(self):
        if self.grid is None:
            self.grid = np.zeros((self.n, self.n), dtype=np.int8)

    def copy(self) -> "Board":
        return Board(self.n, self.grid.copy())

    def occupied_neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        return [
            (nr, nc)
            for nr, nc in moore_neighbors(r, c, self.n)
            if self.grid[nr, nc] != EMPTY
        ]

    def pct_unlike(self, r: int, c: int, my_type: int | None = None) -> float | None:
        """Percentage of unlike occupied neighbors around a real or proposed cell."""
        my_type = my_type if my_type is not None else self.grid[r, c]
        neighbors = self.occupied_neighbors(r, c)
        if not neighbors:
            return None
        unlike = sum(self.grid[nr, nc] != my_type for nr, nc in neighbors)
        return 100.0 * unlike / len(neighbors)

    def empty_cells(self) -> list[tuple[int, int]]:
        rs, cs = np.where(self.grid == EMPTY)
        return list(zip(rs.tolist(), cs.tolist()))

    def occupied_cells(self) -> list[tuple[int, int]]:
        rs, cs = np.where(self.grid != EMPTY)
        return list(zip(rs.tolist(), cs.tolist()))


def random_allocation(n: int, n_h: int, n_m: int, rng: random.Random) -> Board:
    """Create a board with exactly ``n_h`` H agents and ``n_m`` M agents."""
    total_cells = n * n
    if n_h < 0 or n_m < 0 or n_h + n_m > total_cells:
        raise ValueError("Agent counts must be non-negative and fit on the board.")

    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    board = Board(n)

    for r, c in cells[:n_h]:
        board.grid[r, c] = H
    for r, c in cells[n_h:n_h + n_m]:
        board.grid[r, c] = M

    return board


# ---------------------------------------------------------------------------
# Myopic best-response dynamics
# ---------------------------------------------------------------------------

def best_response_move(
    board: Board, r: int, c: int, regime: str, rng: random.Random
) -> bool:
    """Let the selected agent choose a utility-maximizing empty cell or stay."""
    my_type = board.grid[r, c]
    if my_type == EMPTY:
        return False

    options = [(r, c), *board.empty_cells()]
    best_utility = -np.inf
    best_options: list[tuple[int, int]] = []

    for rr, cc in options:
        if (rr, cc) == (r, c):
            x = board.pct_unlike(r, c, my_type)
        else:
            # The selected agent must not count its old cell when evaluating a move.
            board.grid[r, c] = EMPTY
            x = board.pct_unlike(rr, cc, my_type)
            board.grid[r, c] = my_type

        current_utility = utility(x, regime)
        if current_utility > best_utility + 1e-12:
            best_utility = current_utility
            best_options = [(rr, cc)]
        elif abs(current_utility - best_utility) <= 1e-12:
            best_options.append((rr, cc))

    destination = rng.choice(best_options)
    if destination == (r, c):
        return False

    board.grid[destination] = my_type
    board.grid[r, c] = EMPTY
    return True


def run_best_response_dynamics_tracked(
    board: Board, regime: str, max_steps: int, sample_every: int, rng: random.Random
) -> list[dict]:
    """Run one experiment and collect measurements from step zero onward."""
    board = board.copy()
    occupied = board.occupied_cells()
    history = [{"step": 0, **all_measures(board, regime)}]

    for step in range(1, max_steps + 1):
        r, c = rng.choice(occupied)
        if board.grid[r, c] != EMPTY and best_response_move(board, r, c, regime, rng):
            occupied = board.occupied_cells()
        if step % sample_every == 0:
            history.append({"step": step, **all_measures(board, regime)})

    return history


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def measure_avg_happiness(board: Board, regime: str) -> float:
    """Mean own-regime utility, normalized to [0, 1]."""
    peak = {"flat": 1.0, "p100": 50.0}[regime]
    total, count = 0.0, 0
    for r, c in board.occupied_cells():
        x = board.pct_unlike(r, c)
        if x is not None:
            total += utility(x, regime) / peak
            count += 1
    return total / count if count else float("nan")


def measure_mix_deviation(board: Board) -> float:
    """Average absolute deviation from a 50-50 neighborhood mix."""
    occupied = board.occupied_cells()
    if not occupied:
        return float("nan")

    total = 0.0
    for r, c in occupied:
        own_type = board.grid[r, c]
        neighbors = board.occupied_neighbors(r, c)
        if not neighbors:
            continue
        same = sum(board.grid[nr, nc] == own_type for nr, nc in neighbors)
        total += abs(0.5 - same / len(neighbors))
    return total / len(occupied)


def measure_ghetto_rate(board: Board) -> float:
    """Fraction of agents with no unlike occupied neighbors."""
    occupied = board.occupied_cells()
    if not occupied:
        return float("nan")

    ghetto_count = 0
    for r, c in occupied:
        own_type = board.grid[r, c]
        neighbors = board.occupied_neighbors(r, c)
        if not any(board.grid[nr, nc] != own_type for nr, nc in neighbors):
            ghetto_count += 1
    return ghetto_count / len(occupied)


def measure_morans_i(board: Board) -> float:
    """Global Moran's I across directed Moore-adjacent occupied pairs."""
    occupied = board.occupied_cells()
    n_agents = len(occupied)
    if n_agents < 2:
        return float("nan")

    values = {(r, c): 1.0 if board.grid[r, c] == H else -1.0 for r, c in occupied}
    mean_value = sum(values.values()) / n_agents
    numerator = 0.0
    weight_sum = 0.0

    for r, c in occupied:
        xi = values[r, c] - mean_value
        for nr, nc in board.occupied_neighbors(r, c):
            numerator += xi * (values[nr, nc] - mean_value)
            weight_sum += 1.0

    denominator = sum((value - mean_value) ** 2 for value in values.values())
    if weight_sum == 0 or denominator == 0:
        return float("nan")
    return (n_agents / weight_sum) * (numerator / denominator)


def all_measures(board: Board, regime: str) -> dict[str, float]:
    return {
        "ghetto_rate": measure_ghetto_rate(board),
        "mix_deviation": measure_mix_deviation(board),
        "morans_i": measure_morans_i(board),
        "avg_happiness": measure_avg_happiness(board, regime),
    }


MEASURES = ("ghetto_rate", "mix_deviation", "morans_i", "avg_happiness")
MEASURE_TITLES = {
    "ghetto_rate": "Ghetto rate (4.2.6)",
    "mix_deviation": "Mix deviation (4.2.4)",
    "morans_i": "Moran's I (spatial autocorrelation)",
    "avg_happiness": "Average happiness",
}


# ---------------------------------------------------------------------------
# Experiment and console progress bar
# ---------------------------------------------------------------------------

def print_progress(completed: int, total: int, regime: str, width: int = 36) -> None:
    """Render one updating, dependency-free progress bar in the terminal."""
    fraction = completed / total
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    message = (
        f"\rProgress: [{bar}] {fraction:6.1%} "
        f"({completed}/{total} experiments; current regime: {regime})"
    )
    print(message, end="", file=sys.stdout, flush=True)


def run_trajectory_experiment(
    n: int,
    n_h: int,
    n_m: int,
    n_runs: int,
    max_steps: int,
    sample_every: int,
    seed: int,
) -> dict:
    """Run independent experiments for both regimes and track every measure."""
    rng = random.Random(seed)
    n_samples = max_steps // sample_every + 1
    steps = np.arange(0, max_steps + 1, sample_every)
    result = {}
    total_experiments = len(REGIMES) * n_runs
    completed = 0

    print_progress(completed, total_experiments, REGIMES[0])
    for regime in REGIMES:
        arrays = {measure: np.full((n_runs, n_samples), np.nan) for measure in MEASURES}
        for run in range(n_runs):
            start = random_allocation(n, n_h, n_m, rng)
            history = run_best_response_dynamics_tracked(
                start, regime, max_steps, sample_every, rng
            )
            for sample_index, point in enumerate(history):
                for measure in MEASURES:
                    arrays[measure][run, sample_index] = point[measure]

            completed += 1
            print_progress(completed, total_experiments, regime)

        result[regime] = {"steps": steps, **arrays}

    print()  # finish the progress-bar line before later output
    return result


# ---------------------------------------------------------------------------
# Graphs and interpretation
# ---------------------------------------------------------------------------

def plot_trajectories(result: dict, n: int, n_h: int, n_m: int, n_runs: int) -> plt.Figure:
    colors = {"flat": "#4c72b0", "p100": "#55a868"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    for ax, measure in zip(axes.flat, MEASURES):
        for regime in REGIMES:
            steps = result[regime]["steps"]
            data = result[regime][measure]
            mean = np.nanmean(data, axis=0)
            sem = np.nanstd(data, axis=0, ddof=1) / np.sqrt(data.shape[0])
            ax.plot(steps, mean, label=regime, color=colors[regime], linewidth=2)
            ax.fill_between(steps, mean - sem, mean + sem, color=colors[regime], alpha=0.20)

        ax.set_title(MEASURE_TITLES[measure])
        ax.set_xlabel("Best-response step")
        ax.grid(alpha=0.2)

    axes.flat[0].legend(title="Utility regime", loc="best", fontsize=9)
    fig.suptitle(
        "Pancs & Vriend (2007): segregation trajectories\n"
        f"mean +/- SE across {n_runs:,} experiments per regime; "
        f"{n}x{n} board; {n_h} H, {n_m} M, {n*n - n_h - n_m} empty"
    )
    fig.tight_layout()
    return fig


def _early_late_average(trajectory: np.ndarray, fraction: float = 0.2) -> tuple[float, float]:
    """Return mean values from the early and late portions of a trajectory."""
    k = max(1, int(round(len(trajectory) * fraction)))
    return np.nanmean(trajectory[:k]), np.nanmean(trajectory[-k:])


def interpret_trajectories(result: dict) -> str:
    """Create a plain-English, data-driven reading of the plotted trajectories."""
    lines = ["=" * 78, "TEXT INTERPRETATION OF THE TRAJECTORIES", "=" * 78]
    segregation_measures = ("ghetto_rate", "mix_deviation", "morans_i")
    summaries: dict[str, tuple[int, int]] = {}

    for regime in REGIMES:
        lines.append(f"\n--- {regime.upper()} utility ---")
        toward_segregation = 0
        approximately_flat = 0

        for measure in MEASURES:
            mean_trajectory = np.nanmean(result[regime][measure], axis=0)
            early, late = _early_late_average(mean_trajectory)
            delta = late - early
            percentage = float("nan") if early == 0 else 100 * delta / abs(early)
            meaningful = abs(percentage) > 10 or abs(delta) > 0.02

            if measure == "avg_happiness":
                if meaningful:
                    direction = "rises" if delta > 0 else "falls"
                    suffix = f"{direction} as the experiment progresses"
                else:
                    suffix = "stays close to its initial level"
                lines.append(
                    f"  - {MEASURE_TITLES[measure]:<38}: {early:6.3f} -> {late:6.3f} "
                    f"({percentage:+.0f}%); happiness {suffix}."
                )
                continue

            if meaningful:
                toward_segregation += int(delta > 0)
                direction = "toward segregation" if delta > 0 else "toward integration"
                suffix = f"drifts {direction}"
            else:
                approximately_flat += 1
                suffix = "stays close to its starting level"
            lines.append(
                f"  - {MEASURE_TITLES[measure]:<38}: {early:6.3f} -> {late:6.3f} "
                f"({percentage:+.0f}%); {suffix}."
            )

        summaries[regime] = toward_segregation, approximately_flat

    lines += ["\n" + "-" * 78, "OVERALL READING", "-" * 78]
    flat_segregation, _ = summaries["flat"]
    _, p100_flat = summaries["p100"]

    if flat_segregation >= 2:
        lines.append(
            "Under FLAT utility, the segregation measures consistently rise: the "
            "population moves from the initially mixed allocation toward same-type clusters."
        )
    else:
        lines.append(
            "Under FLAT utility, this parameterization does not show a strong, "
            "consistent movement toward segregation across the tracked measures."
        )

    if p100_flat >= 2:
        lines.append(
            "Under P100 utility, the segregation measures remain near their initial "
            "levels: a smooth preference for 50-50 neighborhoods does not produce "
            "the same aggregate drift toward segregation."
        )
    else:
        lines.append(
            "Under P100 utility, one or more segregation measures still changes "
            "meaningfully over the experiment."
        )

    lines.append(
        "\nThe comparison tests Pancs & Vriend's central claim: the shape of the "
        "utility function, especially a discontinuous threshold versus a smooth "
        "single peak, changes the aggregate spatial outcome."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(
        f"Running {N_RUNS:,} experiments per regime on a {BOARD_SIZE}x{BOARD_SIZE} board "
        f"({N_H} H, {N_M} M, {BOARD_SIZE * BOARD_SIZE - N_H - N_M} empty cells)."
    )
    result = run_trajectory_experiment(
        n=BOARD_SIZE,
        n_h=N_H,
        n_m=N_M,
        n_runs=N_RUNS,
        max_steps=MAX_STEPS,
        sample_every=SAMPLE_EVERY,
        seed=SEED,
    )

    figure = plot_trajectories(result, BOARD_SIZE, N_H, N_M, N_RUNS)
    figure.savefig("pancs_vriend_trajectories.png", dpi=150, bbox_inches="tight")
    print("Saved graph: pancs_vriend_trajectories.png")
    plt.show()

    print("\n" + interpret_trajectories(result))
