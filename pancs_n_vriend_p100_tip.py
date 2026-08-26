"""
Pancs & Vriend (2007) style experiment, P100 utility only:
sweep minority fraction to locate the segregation tipping point.

The P100 utility is symmetric and peaks at exactly 50% unlike neighbours.
By varying the fraction of H agents while keeping total agents constant,
we test how numerical imbalance alone can drive segregation even when all
agents prefer a perfectly mixed local neighbourhood.

Outputs:
  1. Segregation measure vs. minority fraction (mean + 95% CI).
  2. Representative final boards for selected minority fractions.
  3. Mean trajectory of Moran's I for a few minority fractions.
  4. Text interpretation identifying the tipping point.

"""

from __future__ import annotations

import random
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
    total_agents: int = 100          # H + M
    n_empty: int = 44                # fixed so density is constant
    n_h_values: tuple = (10, 20, 30, 35, 40, 45, 50, 60, 70, 80, 90)
    n_runs_per_config: int = 300     # independent runs for each n_h
    max_steps: int = 1200
    sample_every: int = 20
    no_move_limit: int = 200
    seed: int = 123

    def validate(self) -> None:
        if self.total_agents + self.n_empty != self.board_size ** 2:
            raise ValueError("Total agents + empty cells must fill the board.")
        for n_h in self.n_h_values:
            if not (0 <= n_h <= self.total_agents):
                raise ValueError(f"n_h={n_h} out of range.")
            n_m = self.total_agents - n_h
            if n_h + n_m + self.n_empty != self.board_size ** 2:
                raise ValueError("Inconsistent board occupancy.")
        if self.max_steps % self.sample_every != 0:
            raise ValueError("max_steps must be divisible by sample_every.")


CFG = ExperimentConfig()
EMPTY, H, M = 0, 1, 2
REGIME = "p100"                     # fixed utility regime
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


# =============================================================================
# Board and utility functions (P100 only)
# =============================================================================

def moore_neighbors(r: int, c: int, n: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                yield nr, nc


def utility_p100(pct_unlike: float | None) -> float:
    """P100 utility: peak at exactly 50% unlike neighbours."""
    if pct_unlike is None:
        return -np.inf
    return pct_unlike if pct_unlike <= 50.0 else 100.0 - pct_unlike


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

    def pct_unlike(self, r: int, c: int, my_type: int,
                   ignore: tuple[int, int] | None = None) -> float | None:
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


def random_allocation(n_h: int, n_m: int, n_empty: int,
                      board_size: int, rng: random.Random) -> Board:
    """Create a random allocation with exactly n_h H agents, n_m M agents,
    and n_empty empty cells."""
    cells = [(r, c) for r in range(board_size) for c in range(board_size)]
    rng.shuffle(cells)
    board = Board(board_size)
    idx = 0
    for _ in range(n_h):
        r, c = cells[idx]; idx += 1
        board.grid[r, c] = H
    for _ in range(n_m):
        r, c = cells[idx]; idx += 1
        board.grid[r, c] = M
    # remaining are empty (already 0)
    return board


# =============================================================================
# Dynamics
# =============================================================================

def best_response_move(
    board: Board,
    origin: tuple[int, int],
    empty_cells: list[tuple[int, int]],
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
        value = utility_p100(pct)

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
# Measures (identical to original)
# =============================================================================

def measure_avg_happiness(board: Board, regime: str = REGIME) -> float:
    peak = 50.0
    values = []
    for r, c in board.occupied_cells():
        pct = board.pct_unlike(r, c, int(board.grid[r, c]))
        if pct is not None:
            values.append(utility_p100(pct) / peak)
    return float(np.mean(values)) if values else float("nan")


def measure_mix_deviation(board: Board) -> float:
    occupied = board.occupied_cells()
    if not occupied:
        return float("nan")
    total = 0.0
    for r, c in occupied:
        own_type = board.grid[r, c]
        neighbors = board.occupied_neighbors(r, c)
        if neighbors:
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


def all_measures(board: Board, regime: str = REGIME) -> dict[str, float]:
    return {
        "ghetto_rate": measure_ghetto_rate(board),
        "mix_deviation": measure_mix_deviation(board),
        "morans_i": measure_morans_i(board),
        "avg_happiness": measure_avg_happiness(board, regime),
    }


# =============================================================================
# Single dynamics run (P100 only)
# =============================================================================

def run_one_dynamics(board: Board, cfg: ExperimentConfig, rng: random.Random) -> dict:
    """Run P100 dynamics until convergence or max_steps; record trajectory."""
    board = board.copy()
    occupied = board.occupied_cells()
    empty = board.empty_cells()
    history = [all_measures(board)]
    snapshots = {0: board.grid.copy()}
    no_move_streak = 0
    move_count = 0
    convergence_step: int | None = None

    for step in range(1, cfg.max_steps + 1):
        origin = rng.choice(occupied)
        moved, destination = best_response_move(board, origin, empty, rng)
        if moved:
            move_count += 1
            no_move_streak = 0
            occupied[occupied.index(origin)] = destination
            empty[empty.index(destination)] = origin
        else:
            no_move_streak += 1

        if step % cfg.sample_every == 0:
            history.append(all_measures(board))

        if no_move_streak >= cfg.no_move_limit:
            convergence_step = step
            snapshots[step] = board.grid.copy()
            break

    actual_last_step = step
    if convergence_step is None:
        convergence_step = cfg.max_steps
    final_measures = all_measures(board)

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


# =============================================================================
# Sweep over minority fraction
# =============================================================================

def run_minority_sweep(cfg: ExperimentConfig) -> dict:
    """Run independent simulations for each n_h, collecting final outcomes."""
    cfg.validate()
    master_rng = random.Random(cfg.seed)
    n_steps = cfg.max_steps // cfg.sample_every + 1

    results = {}
    for n_h in cfg.n_h_values:
        n_m = cfg.total_agents - n_h
        # Pre‑allocate arrays for this configuration
        config_data = {
            "n_h": n_h,
            "n_m": n_m,
            "trajectories": {m: np.full((cfg.n_runs_per_config, n_steps), np.nan)
                             for m in MEASURES},
            "final": {m: np.full(cfg.n_runs_per_config, np.nan) for m in MEASURES},
            "convergence_steps": np.zeros(cfg.n_runs_per_config, dtype=int),
            "move_counts": np.zeros(cfg.n_runs_per_config, dtype=int),
            "final_grids": [],
        }

        for run_idx in range(cfg.n_runs_per_config):
            allocation_rng = random.Random(master_rng.randrange(2**63))
            start_board = random_allocation(n_h, n_m, cfg.n_empty,
                                            cfg.board_size, allocation_rng)
            dynamics_rng = random.Random(master_rng.randrange(2**63))
            outcome = run_one_dynamics(start_board, cfg, dynamics_rng)

            for sample_idx, point in enumerate(outcome["trajectory"]):
                for measure in MEASURES:
                    config_data["trajectories"][measure][run_idx, sample_idx] = point[measure]
            for measure in MEASURES:
                config_data["final"][measure][run_idx] = outcome["final"][measure]
            config_data["convergence_steps"][run_idx] = outcome["convergence_step"]
            config_data["move_counts"][run_idx] = outcome["move_count"]
            config_data["final_grids"].append(outcome["final_grid"])

        results[n_h] = config_data
        print(f"Completed n_h={n_h} ({cfg.n_runs_per_config} runs)")

    return results


# =============================================================================
# Plotting and analysis helpers
# =============================================================================

def mean_and_ci(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(data, axis=0)
    n = np.sum(~np.isnan(data), axis=0)
    sem = np.nanstd(data, axis=0, ddof=1) / np.sqrt(n)
    return mean, 1.96 * sem


def plot_segregation_vs_minority_fraction(results: dict, cfg: ExperimentConfig) -> plt.Figure:
    """Line plots of final segregation measures vs. minority fraction."""
    n_h_values = sorted(results.keys())
    minority_fractions = [n_h / cfg.total_agents for n_h in n_h_values]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, measure in zip(axes, SEGREGATION_MEASURES):
        means = []
        cis = []
        for n_h in n_h_values:
            data = results[n_h]["final"][measure]
            m, ci = mean_and_ci(data.reshape(1, -1))  # we need overall mean not per sample
            means.append(m[0])
            cis.append(ci[0])
        means = np.array(means)
        cis = np.array(cis)
        ax.plot(minority_fractions, means, marker='o', lw=2, color='#17826f')
        ax.fill_between(minority_fractions, means - cis, means + cis,
                        color='#17826f', alpha=0.2)
        ax.set_xlabel("Minority fraction (n_H / total agents)")
        ax.set_ylabel(MEASURE_TITLES[measure])
        ax.set_ylim(*MEASURE_LIMITS[measure])
        ax.grid(alpha=0.3)
        ax.set_title(MEASURE_TITLES[measure], fontweight="bold")
    fig.suptitle(
        f"Final segregation vs. minority fraction under P100 utility\n"
        f"{cfg.board_size}x{cfg.board_size}, {cfg.total_agents} agents, {cfg.n_empty} empty cells; "
        f"error bars = 95% CI over {cfg.n_runs_per_config} runs",
        fontsize=12, fontweight="bold")
    return fig


def plot_representative_boards(results: dict, cfg: ExperimentConfig,
                               selected_fractions: tuple = (0.1, 0.2, 0.3, 0.4, 0.5)) -> plt.Figure:
    """Show a representative final board for selected minority fractions."""
    fig, axes = plt.subplots(1, len(selected_fractions),
                             figsize=(3 * len(selected_fractions), 4),
                             constrained_layout=True)
    cmap = ListedColormap(["#f2f1ed", "#c65b49", "#326a9b"])
    for ax, frac in zip(axes, selected_fractions):
        # find closest n_h in results
        n_h_closest = min(results.keys(), key=lambda x: abs(x / cfg.total_agents - frac))
        config_data = results[n_h_closest]
        # choose run with median final Moran's I for this configuration
        moran_vals = config_data["final"]["morans_i"]
        median_val = np.median(moran_vals)
        rep_idx = int(np.argmin(np.abs(moran_vals - median_val)))
        grid = config_data["final_grids"][rep_idx]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(f"H fraction = {n_h_closest}/{cfg.total_agents}",
                     fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Representative final boards for different minority fractions",
                 fontsize=12, fontweight="bold")
    return fig


def plot_moran_trajectories(results: dict, cfg: ExperimentConfig,
                            selected_n_h: tuple = (10, 30, 50, 70, 90)) -> plt.Figure:
    """Mean Moran's I trajectories for a few minority fractions."""
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    steps = np.arange(0, cfg.max_steps + 1, cfg.sample_every)
    for n_h in selected_n_h:
        config_data = results[n_h]
        traj = config_data["trajectories"]["morans_i"]
        mean, ci = mean_and_ci(traj)
        ax.plot(steps, mean, lw=2, label=f"H fraction={n_h}/{cfg.total_agents}")
        ax.fill_between(steps, mean - ci, mean + ci, alpha=0.15)
    ax.set_xlabel("Best-response step")
    ax.set_ylabel("Mean Moran's I")
    ax.set_ylim(*MEASURE_LIMITS["morans_i"])
    ax.grid(alpha=0.3)
    ax.legend(title="Minority composition")
    ax.set_title("Emergence of segregation over time (P100)", fontweight="bold")
    return fig


# =============================================================================
# Tipping point detection and text interpretation
# =============================================================================

def find_tipping_point(results: dict, measure: str = "morans_i",
                       threshold: float = 0.3) -> float:
    """Return the minority fraction at which mean measure first exceeds threshold."""
    n_h_values = sorted(results.keys())
    fractions = [n_h / results[n_h]["n_h"] for n_h in n_h_values]  # wait: n_h / total_agents
    # Better:
    fractions = [n_h / sum([results[n]["n_m"] + results[n]["n_h"]][0]) for n_h in n_h_values]
    # Actually results[n_h] has n_m stored; total = n_h + n_m. But easier: use cfg total_agents.
    # We'll pass cfg.
    pass

def interpret_results(results: dict, cfg: ExperimentConfig) -> str:
    """Produce a text summary identifying the tipping point."""
    lines = ["=" * 84, "TEXT INTERPRETATION: SEGREGATION TIPPING POINT UNDER P100", "=" * 84]
    lines.append(
        f"Design: {cfg.n_runs_per_config} independent runs per minority fraction. "
        f"Utility regime fixed to P100 (peak at 50% unlike neighbours). "
        f"Board: {cfg.board_size}x{cfg.board_size}, {cfg.total_agents} agents, {cfg.n_empty} empty cells."
    )

    # Compute means for each measure across n_h
    n_h_values = sorted(results.keys())
    fractions = np.array([n_h / cfg.total_agents for n_h in n_h_values])
    for measure in SEGREGATION_MEASURES:
        means = np.array([np.nanmean(results[n_h]["final"][measure]) for n_h in n_h_values])
        lines.append(f"\n{MEASURE_TITLES[measure]}:")
        for frac, mean in zip(fractions, means):
            lines.append(f"  H fraction = {frac:.2f}: mean = {mean:.3f}")

        # Detect tipping point as steepest increase (max positive difference)
        diffs = np.diff(means)
        if len(diffs) > 0:
            steepest_idx = np.argmax(diffs)
            tip_start = fractions[steepest_idx]
            tip_end = fractions[steepest_idx + 1]
            lines.append(
                f"  Steepest increase between H fraction {tip_start:.2f} and {tip_end:.2f} "
                f"(Δ = {diffs[steepest_idx]:.3f})"
            )

    # Overall reading using Moran's I as primary indicator
    moran_means = np.array([np.nanmean(results[n_h]["final"]["morans_i"]) for n_h in n_h_values])
    # Threshold-based tipping point: first fraction where Moran's I > 0.3
    threshold = 0.3
    above = fractions[moran_means > threshold]
    if len(above) > 0:
        tip_fraction = above[0]
        lines.append(
            f"\nUsing Moran's I > {threshold} as segregation criterion, "
            f"the tipping point occurs at H fraction = {tip_fraction:.2f} "
            f"(i.e., minority fraction ≈ {min(tip_fraction, 1 - tip_fraction):.2f})."
        )
    else:
        lines.append(
            f"\nNo tipping point detected at Moran's I > {threshold}; segregation remained low."
        )

    lines.append(
        "\nInterpretation: Even though all agents prefer a 50/50 local mix, "
        "numerical imbalance forces the majority to cluster and the minority to form enclaves. "
        "The tipping point marks the composition below which integrated configurations become unstable."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    results = run_minority_sweep(CFG)

    # Figures
    fig1 = plot_segregation_vs_minority_fraction(results, CFG)
    fig2 = plot_representative_boards(results, CFG)
    fig3 = plot_moran_trajectories(results, CFG)

    print("\n" + interpret_results(results, CFG))
    plt.show()
```
