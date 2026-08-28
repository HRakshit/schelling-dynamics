"""
Mixed-utility experiment: H families follow flat (Schelling) utility,
M families follow P100 utility (Pancs & Vriend 2007).

Runs on three population configurations:
  1) H=50%, M=50%
  2) H=30%, M=70%
  3) H=70%, M=30%

"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from math import log
from typing import Dict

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
    n_runs: int = 1000                 # independent runs
    max_steps: int = 1200
    sample_every: int = 20
    no_move_limit: int = 200
    seed: int = 123

    @property
    def n_empty(self) -> int:
        return self.board_size**2 - self.n_h - self.n_m

    @property
    def label(self) -> str:
        total = self.n_h + self.n_m
        return f"{self.n_h/total:.0%}-{self.n_m/total:.0%}"

    def validate(self) -> None:
        if self.n_h < 0 or self.n_m < 0 or self.n_h + self.n_m > self.board_size**2:
            raise ValueError("Agent counts must be non-negative and fit on the board.")
        if self.max_steps % self.sample_every != 0:
            raise ValueError("max_steps must be divisible by sample_every.")


# Define the three configurations
BASE_SEED = 123
CONFIGS = [
    ExperimentConfig(n_h=50, n_m=50, seed=BASE_SEED),
    ExperimentConfig(n_h=30, n_m=70, seed=BASE_SEED),
    ExperimentConfig(n_h=70, n_m=30, seed=BASE_SEED),
]

EMPTY, H, M = 0, 1, 2
REGIME = "mixed"   # single scenario name

MEASURES = (
    "ghetto_rate",
    "mix_deviation",
    "morans_i",
    "avg_happiness",
    "local_entropy",
    "boundary_length",
    "largest_cluster_share",
    "interaction_asymmetry",
    "welfare_gap",
    "worst_off_utility",
    "vacancy_autocorrelation",
    "neighbour_stability",
)

SEGREGATION_MEASURES = (
    "ghetto_rate",
    "mix_deviation",
    "morans_i",
    "local_entropy",
    "boundary_length",
    "largest_cluster_share",
    "vacancy_autocorrelation",
)

MEASURE_TITLES = {
    "ghetto_rate": "Ghetto rate",
    "mix_deviation": "Mix deviation",
    "morans_i": "Moran's I",
    "avg_happiness": "Average happiness (normalized)",
    "local_entropy": "Local entropy",
    "boundary_length": "Boundary length",
    "largest_cluster_share": "Largest cluster share",
    "interaction_asymmetry": "Interaction asymmetry",
    "welfare_gap": "Welfare gap (H - M)",
    "worst_off_utility": "Worst-off utility (normalized)",
    "vacancy_autocorrelation": "Vacancy autocorrelation",
    "neighbour_stability": "Neighbour stability",
}

MEASURE_LIMITS = {
    "ghetto_rate": (0.0, 1.0),
    "mix_deviation": (0.0, 0.5),
    "morans_i": (-1.0, 1.0),
    "avg_happiness": (0.0, 1.0),
    "local_entropy": (0.0, np.log(2)),
    "boundary_length": (0.0, 1.0),
    "largest_cluster_share": (0.0, 1.0),
    "interaction_asymmetry": (-1.0, 1.0),
    "welfare_gap": (-1.0, 1.0),
    "worst_off_utility": (0.0, 1.0),
    "vacancy_autocorrelation": (-1.0, 1.0),
    "neighbour_stability": (0.0, 1.0),
}

CONFIG_COLORS = {
    "50%-50%": "#17826f",   # teal
    "30%-70%": "#c65b49",   # red
    "70%-30%": "#326a9b",   # blue
}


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


def utility_for_agent(agent_type: int, pct_unlike: float | None) -> float:
    """Return utility for an agent of given type.

    H agents use flat utility: 1 if pct_unlike <= 50 else 0.
    M agents use P100 utility: pct_unlike if <=50, else 100-pct_unlike.
    """
    if pct_unlike is None:
        return -np.inf
    if agent_type == H:
        return 1.0 if pct_unlike <= 50.0 else 0.0
    elif agent_type == M:
        return pct_unlike if pct_unlike <= 50.0 else 100.0 - pct_unlike
    else:
        raise ValueError("Agent type must be H or M")


def utility_normalized(agent_type: int, pct_unlike: float | None) -> float:
    """Utility normalized to [0,1] for each agent type."""
    if pct_unlike is None:
        return float("nan")
    if agent_type == H:
        return 1.0 if pct_unlike <= 50.0 else 0.0
    else:  # M
        return (pct_unlike if pct_unlike <= 50.0 else 100.0 - pct_unlike) / 50.0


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

    def immediate_neighbors(self, r: int, c: int):
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.n and 0 <= nc < self.n:
                yield nr, nc

    def extended_neighbors(self, r: int, c: int):
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.n and 0 <= nc < self.n:
                yield nr, nc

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


def random_allocation(cfg: ExperimentConfig, rng: random.Random) -> Board:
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
    rng: random.Random,
) -> tuple[bool, tuple[int, int] | None]:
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
        value = utility_for_agent(my_type, pct)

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

def measure_avg_happiness(board: Board) -> float:
    """Mean of normalized utility over all agents."""
    vals = []
    for r, c in board.occupied_cells():
        agent_type = board.grid[r, c]
        pct = board.pct_unlike(r, c, agent_type)
        if pct is not None:
            vals.append(utility_normalized(agent_type, pct))
    return float(np.mean(vals)) if vals else float("nan")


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


def measure_local_entropy(board: Board) -> float:
    occupied = board.occupied_cells()
    if not occupied:
        return float("nan")
    total_entropy = 0.0
    for r, c in occupied:
        own = board.grid[r, c]
        neigh = board.occupied_neighbors(r, c)
        if len(neigh) == 0:
            s = 0.5
        else:
            same_count = sum(1 for nr, nc in neigh if board.grid[nr, nc] == own)
            s = same_count / len(neigh)
        if s == 0.0 or s == 1.0:
            h = 0.0
        else:
            h = -s * log(s) - (1 - s) * log(1 - s)
        total_entropy += h
    return total_entropy / len(occupied)


def measure_boundary_length(board: Board) -> float:
    imm_total = 0
    imm_mixed = 0
    for r, c in board.occupied_cells():
        # right
        if c + 1 < board.n and board.grid[r, c + 1] != EMPTY:
            imm_total += 1
            if board.grid[r, c + 1] != board.grid[r, c]:
                imm_mixed += 1
        # down
        if r + 1 < board.n and board.grid[r + 1, c] != EMPTY:
            imm_total += 1
            if board.grid[r + 1, c] != board.grid[r, c]:
                imm_mixed += 1
    I_imm = imm_mixed / imm_total if imm_total > 0 else float("nan")

    ext_total = 0
    ext_mixed = 0
    for r, c in board.occupied_cells():
        # down-right
        if r + 1 < board.n and c + 1 < board.n and board.grid[r + 1, c + 1] != EMPTY:
            ext_total += 1
            if board.grid[r + 1, c + 1] != board.grid[r, c]:
                ext_mixed += 1
        # down-left
        if r + 1 < board.n and c - 1 >= 0 and board.grid[r + 1, c - 1] != EMPTY:
            ext_total += 1
            if board.grid[r + 1, c - 1] != board.grid[r, c]:
                ext_mixed += 1
    I_ext = ext_mixed / ext_total if ext_total > 0 else float("nan")

    if np.isnan(I_imm) or np.isnan(I_ext):
        return float("nan")
    return (I_imm + 0.5 * I_ext) / 1.5


def measure_largest_cluster_share(board: Board) -> float:
    def largest_cluster_size(type_val: int) -> int:
        visited = set()
        max_size = 0
        for r, c in board.occupied_cells():
            if board.grid[r, c] == type_val and (r, c) not in visited:
                stack = [(r, c)]
                visited.add((r, c))
                size = 0
                while stack:
                    cr, cc = stack.pop()
                    size += 1
                    for nr, nc in board.immediate_neighbors(cr, cc):
                        if board.grid[nr, nc] == type_val and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            stack.append((nr, nc))
                if size > max_size:
                    max_size = size
        return max_size

    n_h = sum(1 for r, c in board.occupied_cells() if board.grid[r, c] == H)
    n_m = sum(1 for r, c in board.occupied_cells() if board.grid[r, c] == M)
    if n_h == 0 or n_m == 0:
        return float("nan")
    l_h = largest_cluster_size(H) / n_h
    l_m = largest_cluster_size(M) / n_m
    return max(l_h, l_m)


def measure_interaction_asymmetry(board: Board) -> float:
    sum_m = 0.0
    sum_h = 0.0
    cnt_m = 0
    cnt_h = 0
    for r, c in board.occupied_cells():
        own = board.grid[r, c]
        imm_unlike = 0
        imm_occ = 0
        for nr, nc in board.immediate_neighbors(r, c):
            if board.grid[nr, nc] != EMPTY:
                imm_occ += 1
                if board.grid[nr, nc] != own:
                    imm_unlike += 1
        ext_unlike = 0
        ext_occ = 0
        for nr, nc in board.extended_neighbors(r, c):
            if board.grid[nr, nc] != EMPTY:
                ext_occ += 1
                if board.grid[nr, nc] != own:
                    ext_unlike += 1
        denom = imm_occ + 0.5 * ext_occ
        if denom > 0:
            p = (imm_unlike + 0.5 * ext_unlike) / denom
            if own == M:
                sum_m += p
                cnt_m += 1
            else:
                sum_h += p
                cnt_h += 1
    if cnt_m == 0 or cnt_h == 0:
        return float("nan")
    return (sum_m / cnt_m) - (sum_h / cnt_h)


def measure_welfare_gap(board: Board) -> float:
    def group_avg_happiness(type_val: int) -> float:
        vals = []
        for r, c in board.occupied_cells():
            if board.grid[r, c] == type_val:
                pct = board.pct_unlike(r, c, type_val)
                if pct is not None:
                    vals.append(utility_normalized(type_val, pct))
        return float(np.mean(vals)) if vals else float("nan")

    avg_h = group_avg_happiness(H)
    avg_m = group_avg_happiness(M)
    if np.isnan(avg_h) or np.isnan(avg_m):
        return float("nan")
    return avg_h - avg_m


def measure_worst_off_utility(board: Board) -> float:
    vals = []
    for r, c in board.occupied_cells():
        agent_type = board.grid[r, c]
        pct = board.pct_unlike(r, c, agent_type)
        if pct is not None:
            vals.append(utility_normalized(agent_type, pct))
    return float(min(vals)) if vals else float("nan")


def measure_vacancy_autocorrelation(board: Board) -> float:
    n = board.n
    values = np.zeros((n, n), dtype=float)
    for r in range(n):
        for c in range(n):
            values[r, c] = 1.0 if board.grid[r, c] == EMPTY else 0.0
    flat = values.flatten()
    N = len(flat)
    mean_val = flat.mean()
    numerator = 0.0
    weight_sum = 0.0
    for r in range(n):
        for c in range(n):
            idx = r * n + c
            centered = flat[idx] - mean_val
            for nr, nc in moore_neighbors(r, c, n):
                jdx = nr * n + nc
                weight_sum += 1.0
                numerator += centered * (flat[jdx] - mean_val)
    denominator = ((flat - mean_val) ** 2).sum()
    if weight_sum == 0 or denominator == 0:
        return float("nan")
    return (N / weight_sum) * (numerator / denominator)


def all_measures(board: Board) -> dict[str, float]:
    return {
        "ghetto_rate": measure_ghetto_rate(board),
        "mix_deviation": measure_mix_deviation(board),
        "morans_i": measure_morans_i(board),
        "avg_happiness": measure_avg_happiness(board),
        "local_entropy": measure_local_entropy(board),
        "boundary_length": measure_boundary_length(board),
        "largest_cluster_share": measure_largest_cluster_share(board),
        "interaction_asymmetry": measure_interaction_asymmetry(board),
        "welfare_gap": measure_welfare_gap(board),
        "worst_off_utility": measure_worst_off_utility(board),
        "vacancy_autocorrelation": measure_vacancy_autocorrelation(board),
    }


# =============================================================================
# A single run, and progress feedback
# =============================================================================

def compute_immediate_pairs(board: Board) -> frozenset:
    pairs = set()
    for r, c in board.occupied_cells():
        for nr, nc in ((r + 1, c), (r, c + 1)):
            if 0 <= nr < board.n and 0 <= nc < board.n and board.grid[nr, nc] != EMPTY:
                pair = tuple(sorted([(r, c), (nr, nc)]))
                pairs.add(pair)
    return frozenset(pairs)


def run_one_dynamics(board: Board, cfg: ExperimentConfig,
                     rng: random.Random) -> dict:
    board = board.copy()
    occupied = board.occupied_cells()
    empty = board.empty_cells()
    history = []
    snapshots = {0: board.grid.copy()}
    no_move_streak = 0
    move_count = 0
    move_count_h = 0
    move_count_m = 0
    convergence_step: int | None = None

    prev_pairs = compute_immediate_pairs(board)
    stability_history = []

    current_measures = all_measures(board)
    current_measures["neighbour_stability"] = float("nan")
    history.append(current_measures)
    stability_history.append(float("nan"))

    for step in range(1, cfg.max_steps + 1):
        origin = rng.choice(occupied)
        moved, destination = best_response_move(board, origin, empty, rng)
        if moved:
            move_count += 1
            if board.grid[destination] == H:
                move_count_h += 1
            else:
                move_count_m += 1
            no_move_streak = 0
            occupied[occupied.index(origin)] = destination
            empty[empty.index(destination)] = origin
        else:
            no_move_streak += 1

        if step % cfg.sample_every == 0:
            current_measures = all_measures(board)
            curr_pairs = compute_immediate_pairs(board)
            if prev_pairs:
                stability = len(prev_pairs.intersection(curr_pairs)) / len(prev_pairs)
            else:
                stability = float("nan")
            current_measures["neighbour_stability"] = stability
            history.append(current_measures)
            stability_history.append(stability)
            prev_pairs = curr_pairs

        if no_move_streak >= cfg.no_move_limit:
            convergence_step = step
            snapshots[step] = board.grid.copy()
            break

    actual_last_step = step
    if convergence_step is None:
        convergence_step = cfg.max_steps
    final_measures = all_measures(board)
    if stability_history:
        final_measures["neighbour_stability"] = stability_history[-1]
    else:
        final_measures["neighbour_stability"] = float("nan")

    n_samples = cfg.max_steps // cfg.sample_every + 1
    while len(history) < n_samples:
        history.append(final_measures.copy())

    snapshots[actual_last_step] = board.grid.copy()
    return {
        "trajectory": history,
        "final": final_measures,
        "convergence_step": convergence_step,
        "move_count": move_count,
        "move_count_h": move_count_h,
        "move_count_m": move_count_m,
        "initial_grid": snapshots[0],
        "final_grid": board.grid.copy(),
    }


def print_progress(completed: int, total: int, start_time: float,
                   label: str, width: int = 34) -> None:
    fraction = completed / total
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.perf_counter() - start_time
    remaining = elapsed * (total - completed) / completed if completed else 0.0
    message = f"\r[{label}] Progress [{bar}] {fraction:6.1%}  {completed}/{total} runs  ETA {remaining:5.0f}s"
    print(message, end="", flush=True)


def run_mixed_experiment(cfg: ExperimentConfig) -> dict:
    cfg.validate()
    master_rng = random.Random(cfg.seed)
    n_samples = cfg.max_steps // cfg.sample_every + 1
    result = {
        "steps": np.arange(0, cfg.max_steps + 1, cfg.sample_every),
        "n_h": cfg.n_h,           # store actual counts for later interpretation
        "n_m": cfg.n_m,
        **{measure: np.full((cfg.n_runs, n_samples), np.nan) for measure in MEASURES},
        "final": {measure: np.full(cfg.n_runs, np.nan) for measure in MEASURES},
        "convergence_steps": np.zeros(cfg.n_runs, dtype=int),
        "move_counts": np.zeros(cfg.n_runs, dtype=int),
        "move_counts_h": np.zeros(cfg.n_runs, dtype=int),
        "move_counts_m": np.zeros(cfg.n_runs, dtype=int),
        "final_grids": [],
        "initial_grids": [],
    }
    started = time.perf_counter()

    for run in range(cfg.n_runs):
        allocation_rng = random.Random(master_rng.randrange(2**63))
        start = random_allocation(cfg, allocation_rng)
        result["initial_grids"].append(start.grid.copy())

        dynamics_rng = random.Random(master_rng.randrange(2**63))
        outcome = run_one_dynamics(start, cfg, dynamics_rng)

        for sample_idx, point in enumerate(outcome["trajectory"]):
            for measure in MEASURES:
                result[measure][run, sample_idx] = point[measure]
        for measure in MEASURES:
            result["final"][measure][run] = outcome["final"][measure]
        result["convergence_steps"][run] = outcome["convergence_step"]
        result["move_counts"][run] = outcome["move_count"]
        result["move_counts_h"][run] = outcome["move_count_h"]
        result["move_counts_m"][run] = outcome["move_count_m"]
        result["final_grids"].append(outcome["final_grid"])

        print_progress(run + 1, cfg.n_runs, started, cfg.label)

    print()
    return result


# =============================================================================
# Visual output for multiple configurations
# =============================================================================

def mean_and_ci(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(data, axis=0)
    n = np.sum(~np.isnan(data), axis=0)
    sem = np.nanstd(data, axis=0, ddof=1) / np.sqrt(n)
    return mean, 1.96 * sem


def plot_trajectories(all_results: Dict[str, dict], cfg: ExperimentConfig) -> plt.Figure:
    n_measures = len(MEASURES)
    cols = 3
    rows = (n_measures + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*3.5), constrained_layout=True)
    axes = np.atleast_1d(axes).flatten()

    for idx, measure in enumerate(MEASURES):
        ax = axes[idx]
        for label, result in all_results.items():
            steps = result["steps"]
            mean, ci = mean_and_ci(result[measure])
            color = CONFIG_COLORS.get(label, "#000000")
            ax.plot(steps, mean, lw=2.0, color=color, label=label)
            ax.fill_between(steps, mean - ci, mean + ci, color=color, alpha=0.15)
        ax.set_title(MEASURE_TITLES[measure], fontweight="bold")
        ax.set_xlabel("Best-response step")
        ax.set_ylabel("Mean value")
        if measure in MEASURE_LIMITS:
            ax.set_ylim(*MEASURE_LIMITS[measure])
        ax.grid(alpha=0.2)
        if idx == 0:
            ax.legend(title="Configuration")

    for idx in range(n_measures, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        f"Mixed-utility trajectories: H flat, M P100\n"
        f"{cfg.board_size}x{cfg.board_size} grid, {cfg.n_runs} runs per configuration",
        fontsize=14, fontweight="bold")
    return fig


def plot_final_distributions(all_results: Dict[str, dict], cfg: ExperimentConfig) -> plt.Figure:
    n_measures = len(MEASURES)
    cols = 3
    rows = (n_measures + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*4), constrained_layout=True)
    axes = np.atleast_1d(axes).flatten()
    rng = np.random.default_rng(cfg.seed)

    config_labels = list(all_results.keys())
    n_configs = len(config_labels)

    for idx, measure in enumerate(MEASURES):
        ax = axes[idx]
        positions = np.arange(n_configs)
        datasets = [all_results[label]["final"][measure] for label in config_labels]
        violin = ax.violinplot(datasets, positions=positions, widths=0.7, showmeans=True)
        for i, body in enumerate(violin["bodies"]):
            color = CONFIG_COLORS.get(config_labels[i], "#000000")
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.55)
        for part in ("cmeans", "cbars", "cmins", "cmaxes"):
            violin[part].set_color("#222222")

        for i, values in enumerate(datasets):
            jitter = rng.normal(0, 0.04, size=len(values))
            ax.scatter(np.full(len(values), positions[i]) + jitter, values,
                       s=5, alpha=0.08, color=CONFIG_COLORS.get(config_labels[i], "#000000"),
                       edgecolors="none")

        ax.set_xticks(positions)
        ax.set_xticklabels(config_labels)
        if measure in MEASURE_LIMITS:
            ax.set_ylim(*MEASURE_LIMITS[measure])
        ax.set_ylabel("Final value")
        ax.set_title(MEASURE_TITLES[measure], fontweight="bold")
        ax.grid(axis="y", alpha=0.2)

    for idx in range(n_measures, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Final-state distributions by configuration", fontsize=14, fontweight="bold")
    return fig


def plot_representative_boards(all_results: Dict[str, dict], cfg: ExperimentConfig) -> plt.Figure:
    n_configs = len(all_results)
    fig, axes = plt.subplots(n_configs, 2, figsize=(8, 3.5 * n_configs), constrained_layout=True)
    cmap = ListedColormap(["#f2f1ed", "#c65b49", "#326a9b"])

    for row, (label, result) in enumerate(all_results.items()):
        moran_vals = result["final"]["morans_i"]
        median_val = np.median(moran_vals)
        rep_run = int(np.argmin(np.abs(moran_vals - median_val)))

        ax_start = axes[row, 0]
        ax_final = axes[row, 1]
        ax_start.imshow(result["initial_grids"][rep_run], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax_final.imshow(result["final_grids"][rep_run], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")

        ax_start.set_title(f"{label} - start", fontweight="bold")
        ax_final.set_title(f"{label} - final", fontweight="bold")
        for ax in (ax_start, ax_final):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#666666")

    fig.suptitle("Representative boards (median Moran's I run per configuration)",
                 fontsize=13, fontweight="bold")
    return fig


# =============================================================================
# Text interpretation
# =============================================================================

def bootstrap_ci_of_mean(values: np.ndarray,
                         rng: np.random.Generator,
                         n_boot: int = 3000) -> tuple[float, float]:
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return (float("nan"), float("nan"))
    sampled_indices = rng.integers(0, len(valid), size=(n_boot, len(valid)))
    boot_means = valid[sampled_indices].mean(axis=1)
    return tuple(np.quantile(boot_means, [0.025, 0.975]))


def interpret_results(all_results: Dict[str, dict], cfg: ExperimentConfig) -> str:
    lines = ["=" * 84, "TEXT INTERPRETATION OF MIXED-UTILITY EXPERIMENT (3 CONFIGURATIONS)", "=" * 84]
    lines.append(
        f"Design: {cfg.n_runs:,} independent runs per configuration. Each run begins with a random "
        f"{cfg.board_size}x{cfg.board_size} board. H agents follow flat utility; M agents follow P100.\n"
    )

    rng = np.random.default_rng(cfg.seed + 999)

    for label, result in all_results.items():
        # Use actual counts stored in result
        n_h = result["n_h"]
        n_m = result["n_m"]
        lines.append(f"\n### Configuration: {label} (H={n_h}, M={n_m}) ###")
        lines.append("Mean final values (with 95% bootstrap CI):")
        for measure in MEASURES:
            vals = result["final"][measure]
            mean_val = np.nanmean(vals)
            low, high = bootstrap_ci_of_mean(vals, rng)
            lines.append(
                f"  {MEASURE_TITLES[measure]:<24}  mean {mean_val:.3f}  (CI {low:.3f}–{high:.3f})"
            )
        conv = result["convergence_steps"]
        moves = result["move_counts"]
        moves_h = result["move_counts_h"]
        moves_m = result["move_counts_m"]
        lines.append(
            f"  Median convergence step: {np.median(conv):.0f}; "
            f"mean moves: {np.mean(moves):.1f} (H: {np.mean(moves_h):.1f}, M: {np.mean(moves_m):.1f})"
        )
        wg = np.nanmean(result["final"]["welfare_gap"])
        ia = np.nanmean(result["final"]["interaction_asymmetry"])
        lines.append(
            f"  Welfare gap (H-M): {wg:+.3f}; interaction asymmetry: {ia:+.3f}"
        )

    lines.append("\n" + "=" * 84)
    lines.append("COMPARISON ACROSS CONFIGURATIONS")
    for measure in SEGREGATION_MEASURES:
        vals_per_cfg = []
        for label in all_results:
            vals = all_results[label]["final"][measure]
            vals_per_cfg.append((label, np.nanmean(vals)))
        line = f"{MEASURE_TITLES[measure]:<24} "
        for label, mean_val in vals_per_cfg:
            line += f"{label}: {mean_val:.3f}  "
        lines.append(line)

    lines.append("\n" + "=" * 84)
    return "\n".join(lines)


# =============================================================================
# Main execution
# =============================================================================

if __name__ == "__main__":
    all_results = {}
    for cfg in CONFIGS:
        print(f"\nRunning configuration: {cfg.label} (H={cfg.n_h}, M={cfg.n_m})")
        res = run_mixed_experiment(cfg)
        all_results[cfg.label] = res

    # Generate comparative figures
    fig1 = plot_trajectories(all_results, CONFIGS[0])
    fig2 = plot_final_distributions(all_results, CONFIGS[0])
    fig3 = plot_representative_boards(all_results, CONFIGS[0])

    # Print text interpretation
    print("\n" + interpret_results(all_results, CONFIGS[0]))

    plt.show()
