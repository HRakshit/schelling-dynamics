"""
Pancs & Vriend (2007): paired best-response experiment

Final outputs only:
  1. Three matplotlib figures (trajectories, final-state distributions,
     and representative board snapshots).
  2. A text interpretation based on paired final-state comparisons.

Each paired run starts with exactly the same 12 x 12 allocation for both
utility regimes: 50 H agents, 50 M agents, and 44 empty cells. The two
regimes then evolve independently from those matching initial conditions.

Dependencies: Python standard library, numpy, matplotlib.
"""

from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class ExperimentConfig:
    board_size: int = 12
    n_h: int = 50
    n_m: int = 50
    n_runs: int = 1000                 # paired starting boards
    max_steps: int = 1200              # safety ceiling per regime per run
    sample_every: int = 20
    no_move_limit: int = 200           # convergence: consecutive no-move picks
    seed: int = 123

    @property
    def n_empty(self) -> int:
        return self.board_size**2 - self.n_h - self.n_m

    def validate(self) -> None:
        if self.n_h < 0 or self.n_m < 0 or self.n_h + self.n_m > self.board_size**2:
            raise ValueError("Agent counts must be non-negative and fit on the board.")
        if self.max_steps % self.sample_every != 0:
            raise ValueError("max_steps must be divisible by sample_every.")


CFG = ExperimentConfig()
EMPTY, H, M = 0, 1, 2
REGIMES = ("flat", "p100")
MEASURES = ("ghetto_rate", "mix_deviation", "morans_i", "avg_happiness")
SEGREGATION_MEASURES = ("ghetto_rate", "mix_deviation", "morans_i")

MEASURE_TITLES = {
    "ghetto_rate": "Ghetto rate",
    "mix_deviation": "Mix deviation",
    "morans_i": "Moran's I",
    "avg_happiness": "Average happiness",
}
MEASURE_LIMITS = {
    "ghetto_rate": (0.0, 1.0),
    "mix_deviation": (0.0, 0.5),
    "morans_i": (-1.0, 1.0),
    "avg_happiness": (0.0, 1.0),
}
COLORS = {"flat": "#375a9e", "p100": "#17826f"}


# =============================================================================
# Board and utility functions
# =============================================================================

def moore_neighbors(r: int, c: int, n: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                yield nr, nc


def utility(pct_unlike: float | None, regime: str) -> float:
    """Utility ordered exactly as required for best-response selection."""
    if pct_unlike is None:
        return -np.inf
    if regime == "flat":
        return 1.0 if pct_unlike <= 50.0 else 0.0
    if regime == "p100":
        return pct_unlike if pct_unlike <= 50.0 else 100.0 - pct_unlike
    raise ValueError(f"Unknown utility regime: {regime}")


@dataclass
class Board:
    n: int
    grid: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        if self.grid is None:
            self.grid = np.zeros((self.n, self.n), dtype=np.int8)

    def copy(self) -> "Board":
        return Board(self.n, self.grid.copy())

    def occupied_cells(self) -> list[tuple[int, int]]:
        rows, cols = np.where(self.grid != EMPTY)
        return list(zip(rows.tolist(), cols.tolist()))

    def empty_cells(self) -> list[tuple[int, int]]:
        rows, cols = np.where(self.grid == EMPTY)
        return list(zip(rows.tolist(), cols.tolist()))

    def occupied_neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        return [
            (nr, nc)
            for nr, nc in moore_neighbors(r, c, self.n)
            if self.grid[nr, nc] != EMPTY
        ]

    def pct_unlike(self, r: int, c: int, my_type: int, ignore: tuple[int, int] | None = None) -> float | None:
        """Unlike-neighbor percentage for a hypothetical agent placement.

        ``ignore`` removes the moving agent's old position when it happens to
        neighbor a candidate destination. This avoids mutating the board while
        evaluating every potential move.
        """
        occupied_count = 0
        unlike_count = 0
        for nr, nc in moore_neighbors(r, c, self.n):
            if (nr, nc) == ignore or self.grid[nr, nc] == EMPTY:
                continue
            occupied_count += 1
            unlike_count += int(self.grid[nr, nc] != my_type)
        if occupied_count == 0:
            return None
        return 100.0 * unlike_count / occupied_count


def random_allocation(cfg: ExperimentConfig, rng: random.Random) -> Board:
    """Create one exact random allocation: 50 H, 50 M, and 44 empty."""
    cells = [(r, c) for r in range(cfg.board_size) for c in range(cfg.board_size)]
    rng.shuffle(cells)
    board = Board(cfg.board_size)
    for r, c in cells[:cfg.n_h]:
        board.grid[r, c] = H
    for r, c in cells[cfg.n_h:cfg.n_h + cfg.n_m]:
        board.grid[r, c] = M
    return board


# =============================================================================
# Dynamics
# =============================================================================

def best_response_move(
    board: Board,
    origin: tuple[int, int],
    empty_cells: list[tuple[int, int]],
    regime: str,
    rng: random.Random,
) -> tuple[bool, tuple[int, int] | None]:
    """Evaluate every empty cell plus staying put; return move outcome/destination."""
    r, c = origin
    my_type = board.grid[r, c]
    if my_type == EMPTY:
        return False, None

    options = [origin, *empty_cells]
    best_value = -np.inf
    best_options: list[tuple[int, int]] = []

    for destination in options:
        rr, cc = destination
        if destination == origin:
            pct = board.pct_unlike(r, c, my_type)
        else:
            pct = board.pct_unlike(rr, cc, my_type, ignore=origin)
        value = utility(pct, regime)

        if value > best_value + 1e-12:
            best_value = value
            best_options = [destination]
        elif abs(value - best_value) <= 1e-12:
            best_options.append(destination)

    destination = rng.choice(best_options)
    if destination == origin:
        return False, None

    board.grid[destination] = my_type
    board.grid[origin] = EMPTY
    return True, destination


# =============================================================================
# Measures
# =============================================================================

def measure_avg_happiness(board: Board, regime: str) -> float:
    peak = 1.0 if regime == "flat" else 50.0
    values = []
    for r, c in board.occupied_cells():
        pct = board.pct_unlike(r, c, int(board.grid[r, c]))
        if pct is not None:
            values.append(utility(pct, regime) / peak)
    return float(np.mean(values)) if values else float("nan")


def measure_mix_deviation(board: Board) -> float:
    occupied = board.occupied_cells()
    if not occupied:
        return float("nan")
    total = 0.0
    for r, c in occupied:
        own_type = board.grid[r, c]
        neighbors = board.occupied_neighbors(r, c)
        if neighbors:  # isolated agents contribute zero, as in the original measure
            same_count = sum(board.grid[nr, nc] == own_type for nr, nc in neighbors)
            total += abs(0.5 - same_count / len(neighbors))
    return total / len(occupied)


def measure_ghetto_rate(board: Board) -> float:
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
    occupied = board.occupied_cells()
    n_agents = len(occupied)
    if n_agents < 2:
        return float("nan")
    values = {(r, c): 1.0 if board.grid[r, c] == H else -1.0 for r, c in occupied}
    mean_value = sum(values.values()) / n_agents
    numerator = 0.0
    weight_sum = 0.0
    for r, c in occupied:
        centered_i = values[r, c] - mean_value
        for nr, nc in board.occupied_neighbors(r, c):
            numerator += centered_i * (values[nr, nc] - mean_value)
            weight_sum += 1.0
    denominator = sum((value - mean_value) ** 2 for value in values.values())
    return (n_agents / weight_sum) * (numerator / denominator) if weight_sum and denominator else float("nan")


def all_measures(board: Board, regime: str) -> dict[str, float]:
    return {
        "ghetto_rate": measure_ghetto_rate(board),
        "mix_deviation": measure_mix_deviation(board),
        "morans_i": measure_morans_i(board),
        "avg_happiness": measure_avg_happiness(board, regime),
    }


# =============================================================================
# A single run, paired experiment, and progress feedback
# =============================================================================

def run_one_dynamics(board: Board, regime: str, cfg: ExperimentConfig, rng: random.Random) -> dict:
    """Run a regime until convergence or its maximum step limit.

    A trajectory is recorded at every regular sample point. Once converged,
    its final values are carried forward through remaining sample points so
    that mean trajectories retain a common x-axis across all runs.
    """
    board = board.copy()
    occupied = board.occupied_cells()
    empty = board.empty_cells()
    history = [all_measures(board, regime)]
    snapshots = {0: board.grid.copy()}
    no_move_streak = 0
    move_count = 0
    convergence_step: int | None = None

    for step in range(1, cfg.max_steps + 1):
        origin = rng.choice(occupied)
        moved, destination = best_response_move(board, origin, empty, regime, rng)
        if moved:
            move_count += 1
            no_move_streak = 0
            # Update coordinate lists incrementally rather than rescanning the grid.
            occupied[occupied.index(origin)] = destination
            empty[empty.index(destination)] = origin
        else:
            no_move_streak += 1

        if step % cfg.sample_every == 0:
            history.append(all_measures(board, regime))

        if no_move_streak >= cfg.no_move_limit:
            convergence_step = step
            snapshots[step] = board.grid.copy()
            break

    actual_last_step = step
    if convergence_step is None:
        convergence_step = cfg.max_steps
    final_measures = all_measures(board, regime)

    # Common trajectory length is essential for run-wise and regime-wise means.
    n_samples = cfg.max_steps // cfg.sample_every + 1
    while len(history) < n_samples:
        history.append(final_measures.copy())

    snapshots[actual_last_step] = board.grid.copy()
    return {
        "trajectory": history,
        "final": final_measures,
        "convergence_step": convergence_step,
        "move_count": move_count,
        "initial_grid": snapshots[0],
        "final_grid": board.grid.copy(),
    }


def print_progress(completed: int, total: int, start_time: float, width: int = 34) -> None:
    fraction = completed / total
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.perf_counter() - start_time
    remaining = elapsed * (total - completed) / completed if completed else 0.0
    message = f"\rProgress [{bar}] {fraction:6.1%}  {completed}/{total} paired runs  ETA {remaining:5.0f}s"
    print(message, end="", flush=True)


def run_paired_experiment(cfg: ExperimentConfig) -> dict:
    """Run flat and p100 from matching initial boards, one pair at a time."""
    cfg.validate()
    master_rng = random.Random(cfg.seed)
    n_samples = cfg.max_steps // cfg.sample_every + 1
    result = {
        regime: {
            "steps": np.arange(0, cfg.max_steps + 1, cfg.sample_every),
            **{measure: np.full((cfg.n_runs, n_samples), np.nan) for measure in MEASURES},
            "final": {measure: np.full(cfg.n_runs, np.nan) for measure in MEASURES},
            "convergence_steps": np.zeros(cfg.n_runs, dtype=int),
            "move_counts": np.zeros(cfg.n_runs, dtype=int),
            "final_grids": [],
        }
        for regime in REGIMES
    }
    initial_grids: list[np.ndarray] = []
    started = time.perf_counter()

    for run in range(cfg.n_runs):
        allocation_rng = random.Random(master_rng.randrange(2**63))
        start = random_allocation(cfg, allocation_rng)
        initial_grids.append(start.grid.copy())

        for regime in REGIMES:
            dynamics_rng = random.Random(master_rng.randrange(2**63))
            outcome = run_one_dynamics(start, regime, cfg, dynamics_rng)
            for sample_index, point in enumerate(outcome["trajectory"]):
                for measure in MEASURES:
                    result[regime][measure][run, sample_index] = point[measure]
            for measure in MEASURES:
                result[regime]["final"][measure][run] = outcome["final"][measure]
            result[regime]["convergence_steps"][run] = outcome["convergence_step"]
            result[regime]["move_counts"][run] = outcome["move_count"]
            result[regime]["final_grids"].append(outcome["final_grid"])

        print_progress(run + 1, cfg.n_runs, started)

    print()
    result["initial_grids"] = initial_grids
    return result


# =============================================================================
# Visual output
# =============================================================================

def mean_and_ci(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal-approximation 95% confidence interval for a run-wise mean."""
    mean = np.nanmean(data, axis=0)
    n = np.sum(~np.isnan(data), axis=0)
    sem = np.nanstd(data, axis=0, ddof=1) / np.sqrt(n)
    return mean, 1.96 * sem


def plot_trajectories(result: dict, cfg: ExperimentConfig) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    for axis, measure in zip(axes.flat, MEASURES):
        for regime in REGIMES:
            mean, ci = mean_and_ci(result[regime][measure])
            steps = result[regime]["steps"]
            axis.plot(steps, mean, lw=2.4, color=COLORS[regime], label=regime.upper())
            axis.fill_between(steps, mean - ci, mean + ci, color=COLORS[regime], alpha=0.18)
        axis.set_title(MEASURE_TITLES[measure], fontweight="bold")
        axis.set_xlabel("Best-response step")
        axis.set_ylabel("Mean value")
        axis.set_ylim(*MEASURE_LIMITS[measure])
        axis.grid(alpha=0.2)
    axes[0, 0].legend(title="Utility regime")
    fig.suptitle(
        f"Paired trajectories: {cfg.n_runs:,} matching starting boards per regime\n"
        f"{cfg.board_size}x{cfg.board_size}; {cfg.n_h} H, {cfg.n_m} M, {cfg.n_empty} empty; shaded bands = 95% CI",
        fontsize=13,
        fontweight="bold",
    )
    return fig


def plot_final_distributions(result: dict, cfg: ExperimentConfig) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    rng = np.random.default_rng(cfg.seed)
    for axis, measure in zip(axes.flat, MEASURES):
        flat_values = result["flat"]["final"][measure]
        p100_values = result["p100"]["final"][measure]
        positions = [0, 1]
        violin = axis.violinplot([flat_values, p100_values], positions=positions, widths=0.72, showmeans=True)
        for body, color in zip(violin["bodies"], [COLORS["flat"], COLORS["p100"]]):
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.55)
        for part in ("cmeans", "cbars", "cmins", "cmaxes"):
            violin[part].set_color("#222222")

        # Light jittered observations show the run-level distribution without clutter.
        for position, values, color in zip(positions, [flat_values, p100_values], [COLORS["flat"], COLORS["p100"]]):
            jitter = rng.normal(0, 0.045, size=len(values))
            axis.scatter(np.full(len(values), position) + jitter, values, s=5, alpha=0.08, color=color, edgecolors="none")

        axis.set_xticks(positions, ["FLAT", "P100"])
        axis.set_ylim(*MEASURE_LIMITS[measure])
        axis.set_ylabel("Final value")
        axis.set_title(MEASURE_TITLES[measure], fontweight="bold")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Final-state distributions across paired runs", fontsize=14, fontweight="bold")
    return fig


def plot_representative_boards(result: dict, cfg: ExperimentConfig) -> plt.Figure:
    """Show the median-Moran's-I paired run: shared start and final boards."""
    paired_midpoint = np.median((result["flat"]["final"]["morans_i"] + result["p100"]["final"]["morans_i"]) / 2)
    representative_run = int(np.argmin(np.abs(
        (result["flat"]["final"]["morans_i"] + result["p100"]["final"]["morans_i"]) / 2 - paired_midpoint
    )))

    boards = [
        ("Shared random start", result["initial_grids"][representative_run]),
        ("FLAT final state", result["flat"]["final_grids"][representative_run]),
        ("P100 final state", result["p100"]["final_grids"][representative_run]),
    ]
    cmap = ListedColormap(["#f2f1ed", "#c65b49", "#326a9b"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), constrained_layout=True)
    for axis, (title, grid) in zip(axes, boards):
        axis.imshow(grid, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axis.set_title(title, fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#666666")
    fig.suptitle("Representative paired run (median combined final Moran's I)", fontsize=13, fontweight="bold")
    return fig


# =============================================================================
# Text interpretation
# =============================================================================

def bootstrap_ci_of_mean_difference(differences: np.ndarray, rng: np.random.Generator, n_boot: int = 3000) -> tuple[float, float]:
    """Non-parametric 95% bootstrap CI for the paired mean difference."""
    values = differences[~np.isnan(differences)]
    sampled_indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot_means = values[sampled_indices].mean(axis=1)
    return tuple(np.quantile(boot_means, [0.025, 0.975]))


def cohens_d_paired(differences: np.ndarray) -> float:
    values = differences[~np.isnan(differences)]
    sd = values.std(ddof=1)
    return float(values.mean() / sd) if sd > 0 else float("nan")


def interpret_results(result: dict, cfg: ExperimentConfig) -> str:
    lines = ["=" * 84, "TEXT INTERPRETATION OF THE PAIRED EXPERIMENT", "=" * 84]
    lines.append(
        f"Design: {cfg.n_runs:,} paired runs. Every FLAT/P100 pair began from the same "
        f"random {cfg.board_size}x{cfg.board_size} board containing {cfg.n_h} H agents, "
        f"{cfg.n_m} M agents, and {cfg.n_empty} empty cells."
    )
    lines.append("Final comparisons report FLAT minus P100; positive values favor more of the named measure under FLAT.\n")

    rng = np.random.default_rng(cfg.seed + 999)
    for measure in MEASURES:
        flat = result["flat"]["final"][measure]
        p100 = result["p100"]["final"][measure]
        difference = flat - p100
        low, high = bootstrap_ci_of_mean_difference(difference, rng)
        d = cohens_d_paired(difference)
        lines.append(
            f"{MEASURE_TITLES[measure]:<18}  FLAT {np.mean(flat):.3f} | P100 {np.mean(p100):.3f} "
            f"| paired difference {np.mean(difference):+.3f} "
            f"(95% bootstrap CI {low:+.3f} to {high:+.3f}; paired Cohen's d = {d:+.2f})"
        )

    flat_conv = result["flat"]["convergence_steps"]
    p100_conv = result["p100"]["convergence_steps"]
    flat_moves = result["flat"]["move_counts"]
    p100_moves = result["p100"]["move_counts"]
    lines += ["", "CONVERGENCE AND MOBILITY"]
    lines.append(
        f"FLAT: median convergence at step {np.median(flat_conv):.0f}; "
        f"mean moves per run {np.mean(flat_moves):.1f}."
    )
    lines.append(
        f"P100: median convergence at step {np.median(p100_conv):.0f}; "
        f"mean moves per run {np.mean(p100_moves):.1f}."
    )

    flat_higher = []
    for measure in SEGREGATION_MEASURES:
        diff = result["flat"]["final"][measure] - result["p100"]["final"][measure]
        low, _ = bootstrap_ci_of_mean_difference(diff, rng)
        if low > 0:
            flat_higher.append(measure)

    lines += ["", "OVERALL READING"]
    if len(flat_higher) >= 2:
        named = ", ".join(MEASURE_TITLES[m].lower() for m in flat_higher)
        lines.append(
            f"FLAT ends more segregated than P100 on {named}; their paired confidence "
            "intervals exclude no difference. The trajectory and board figures show how "
            "this divergence develops from identical initial allocations."
        )
    else:
        lines.append(
            "At this configuration, the paired comparisons do not show a consistent, "
            "statistically clear pattern of greater final segregation under FLAT."
        )
    lines.append(
        "The comparison isolates the effect of utility shape: the initial population "
        "composition and spatial arrangement are matched within each pair, while the "
        "subsequent best-response dynamics differ by regime."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    results = run_paired_experiment(CFG)

    # Final output: graphs and the interpretation only.
    plot_trajectories(results, CFG)
    plot_final_distributions(results, CFG)
    plot_representative_boards(results, CFG)
    print("\n" + interpret_results(results, CFG))
    plt.show()
