"""
Schelling (1971) and Pancs & Vriend (2007): paired best-response experiment

Each paired run starts with exactly the same 12 x 12 allocation for both
utility regimes: 50 H agents, 50 M agents, and 44 empty cells. The two
regimes then evolve independently from those matching initial conditions.

"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from math import log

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

# Updated measure list: all state measures plus the process measure "neighbour_stability"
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
    "avg_happiness": "Average happiness",
    "local_entropy": "Local entropy",
    "boundary_length": "Boundary length",
    "largest_cluster_share": "Largest cluster share",
    "interaction_asymmetry": "Interaction asymmetry",
    "welfare_gap": "Welfare gap",
    "worst_off_utility": "Worst-off utility",
    "vacancy_autocorrelation": "Vacancy autocorrelation",
    "neighbour_stability": "Neighbour stability",
}

MEASURE_LIMITS = {
    "ghetto_rate": (0.0, 1.0),
    "mix_deviation": (0.0, 0.5),
    "morans_i": (-1.0, 1.0),
    "avg_happiness": (0.0, 1.0),
    "local_entropy": (0.0, np.log(2)),           # entropy max is ln(2)
    "boundary_length": (0.0, 1.0),
    "largest_cluster_share": (0.0, 1.0),
    "interaction_asymmetry": (-1.0, 1.0),
    "welfare_gap": (-1.0, 1.0),
    "worst_off_utility": (0.0, 1.0),
    "vacancy_autocorrelation": (-1.0, 1.0),
    "neighbour_stability": (0.0, 1.0),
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

    def immediate_neighbors(self, r: int, c: int):
        """Yield side-adjacent coordinates within board."""
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.n and 0 <= nc < self.n:
                yield nr, nc

    def extended_neighbors(self, r: int, c: int):
        """Yield diagonal coordinates within board."""
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.n and 0 <= nc < self.n:
                yield nr, nc

    def pct_unlike(self, r: int, c: int, my_type: int,
                   ignore: tuple[int, int] | None = None) -> float | None:
        """Unlike-neighbor percentage for a hypothetical agent placement."""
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
    """Average Shannon entropy of same-type fraction over occupied cells."""
    occupied = board.occupied_cells()
    if not occupied:
        return float("nan")
    total_entropy = 0.0
    for r, c in occupied:
        own = board.grid[r, c]
        neigh = board.occupied_neighbors(r, c)
        if len(neigh) == 0:
            s = 0.5  # convention: isolated agent considered balanced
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
    """Combined boundary length using immediate weight 1 and extended weight 0.5."""
    # Immediate pairs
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

    # Extended (diagonal) pairs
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
    """Maximum of largest cluster shares for H and M, using side-adjacency."""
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
    """Difference: average effective unlike share for M vs H."""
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


def measure_welfare_gap(board: Board, regime: str) -> float:
    """Average happiness difference: H minus M."""
    def group_avg_happiness(type_val: int) -> float:
        vals = []
        for r, c in board.occupied_cells():
            if board.grid[r, c] == type_val:
                pct = board.pct_unlike(r, c, type_val)
                if pct is not None:
                    if regime == "flat":
                        u = utility(pct, regime)
                    else:
                        u = utility(pct, regime) / 50.0
                    vals.append(u)
        return float(np.mean(vals)) if vals else float("nan")

    avg_h = group_avg_happiness(H)
    avg_m = group_avg_happiness(M)
    if np.isnan(avg_h) or np.isnan(avg_m):
        return float("nan")
    return avg_h - avg_m


def measure_worst_off_utility(board: Board, regime: str) -> float:
    """Minimum normalised utility over all occupied agents."""
    vals = []
    for r, c in board.occupied_cells():
        pct = board.pct_unlike(r, c, board.grid[r, c])
        if pct is not None:
            if regime == "flat":
                u = utility(pct, regime)
            else:
                u = utility(pct, regime) / 50.0
            vals.append(u)
    return float(min(vals)) if vals else float("nan")


def measure_vacancy_autocorrelation(board: Board) -> float:
    """Moran's I on vacancy indicator over all 144 plots, Moore adjacency."""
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


def all_measures(board: Board, regime: str) -> dict[str, float]:
    return {
        "ghetto_rate": measure_ghetto_rate(board),
        "mix_deviation": measure_mix_deviation(board),
        "morans_i": measure_morans_i(board),
        "avg_happiness": measure_avg_happiness(board, regime),
        "local_entropy": measure_local_entropy(board),
        "boundary_length": measure_boundary_length(board),
        "largest_cluster_share": measure_largest_cluster_share(board),
        "interaction_asymmetry": measure_interaction_asymmetry(board),
        "welfare_gap": measure_welfare_gap(board, regime),
        "worst_off_utility": measure_worst_off_utility(board, regime),
        "vacancy_autocorrelation": measure_vacancy_autocorrelation(board),
    }


# =============================================================================
# A single run, paired experiment, and progress feedback
# =============================================================================

def compute_immediate_pairs(board: Board) -> frozenset:
    """Return a frozenset of unordered pairs (sorted tuples) that are immediate (side) neighbours and both occupied."""
    pairs = set()
    for r, c in board.occupied_cells():
        for nr, nc in ((r + 1, c), (r, c + 1)):
            if 0 <= nr < board.n and 0 <= nc < board.n and board.grid[nr, nc] != EMPTY:
                pair = tuple(sorted([(r, c), (nr, nc)]))
                pairs.add(pair)
    return frozenset(pairs)


def run_one_dynamics(board: Board, regime: str, cfg: ExperimentConfig,
                     rng: random.Random) -> dict:
    """Run a regime until convergence or its maximum step limit."""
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

    # Neighbour stability tracking
    prev_pairs = compute_immediate_pairs(board)
    stability_history = []

    # Initial sample at step 0
    current_measures = all_measures(board, regime)
    current_measures["neighbour_stability"] = float("nan")  # undefined for first point
    history.append(current_measures)
    stability_history.append(float("nan"))

    for step in range(1, cfg.max_steps + 1):
        origin = rng.choice(occupied)
        moved, destination = best_response_move(board, origin, empty, regime, rng)
        if moved:
            move_count += 1
            # Track type of mover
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
            current_measures = all_measures(board, regime)
            # Compute neighbour stability between previous sampled state and now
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
    final_measures = all_measures(board, regime)
    # Final stability: use last computed stability value, if any
    if stability_history:
        final_measures["neighbour_stability"] = stability_history[-1]
    else:
        final_measures["neighbour_stability"] = float("nan")

    # Common trajectory length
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
            "move_counts_h": np.zeros(cfg.n_runs, dtype=int),
            "move_counts_m": np.zeros(cfg.n_runs, dtype=int),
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
            result[regime]["move_counts_h"][run] = outcome["move_count_h"]
            result[regime]["move_counts_m"][run] = outcome["move_count_m"]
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
    """Plot all trajectory measures in a grid."""
    n_measures = len(MEASURES)
    cols = 3
    rows = (n_measures + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*3.5), constrained_layout=True)
    axes = np.atleast_1d(axes).flatten()
    for idx, measure in enumerate(MEASURES):
        ax = axes[idx]
        for regime in REGIMES:
            mean, ci = mean_and_ci(result[regime][measure])
            steps = result[regime]["steps"]
            ax.plot(steps, mean, lw=2.0, color=COLORS[regime], label=regime.upper())
            ax.fill_between(steps, mean - ci, mean + ci, color=COLORS[regime], alpha=0.15)
        ax.set_title(MEASURE_TITLES[measure], fontweight="bold")
        ax.set_xlabel("Best-response step")
        ax.set_ylabel("Mean value")
        if measure in MEASURE_LIMITS:
            ax.set_ylim(*MEASURE_LIMITS[measure])
        ax.grid(alpha=0.2)
    # Hide unused axes
    for idx in range(n_measures, len(axes)):
        axes[idx].set_visible(False)
    # Add legend to the first subplot
    if n_measures > 0:
        axes[0].legend(title="Utility regime")
    fig.suptitle(
        f"Paired trajectories: {cfg.n_runs:,} matching starting boards per regime\n"
        f"{cfg.board_size}x{cfg.board_size}; {cfg.n_h} H, {cfg.n_m} M, {cfg.n_empty} empty; shaded bands = 95% CI",
        fontsize=14, fontweight="bold")
    return fig


def plot_final_distributions(result: dict, cfg: ExperimentConfig) -> plt.Figure:
    """Violin plots for final values of each measure."""
    n_measures = len(MEASURES)
    cols = 3
    rows = (n_measures + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*3.5), constrained_layout=True)
    axes = np.atleast_1d(axes).flatten()
    rng = np.random.default_rng(cfg.seed)
    for idx, measure in enumerate(MEASURES):
        ax = axes[idx]
        flat_values = result["flat"]["final"][measure]
        p100_values = result["p100"]["final"][measure]
        positions = [0, 1]
        violin = ax.violinplot([flat_values, p100_values], positions=positions,
                               widths=0.7, showmeans=True)
        for body, color in zip(violin["bodies"], [COLORS["flat"], COLORS["p100"]]):
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.55)
        for part in ("cmeans", "cbars", "cmins", "cmaxes"):
            violin[part].set_color("#222222")
        for position, values, color in zip(positions, [flat_values, p100_values],
                                           [COLORS["flat"], COLORS["p100"]]):
            jitter = rng.normal(0, 0.04, size=len(values))
            ax.scatter(np.full(len(values), position) + jitter, values,
                       s=5, alpha=0.08, color=color, edgecolors="none")
        ax.set_xticks(positions)
        ax.set_xticklabels(["FLAT", "P100"])
        if measure in MEASURE_LIMITS:
            ax.set_ylim(*MEASURE_LIMITS[measure])
        ax.set_ylabel("Final value")
        ax.set_title(MEASURE_TITLES[measure], fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
    for idx in range(n_measures, len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle("Final-state distributions across paired runs", fontsize=14, fontweight="bold")
    return fig


def plot_representative_boards(result: dict, cfg: ExperimentConfig) -> plt.Figure:
    """Show the median-Moran's-I paired run: shared start and final boards."""
    paired_midpoint = np.median((result["flat"]["final"]["morans_i"] +
                                 result["p100"]["final"]["morans_i"]) / 2)
    representative_run = int(np.argmin(np.abs(
        (result["flat"]["final"]["morans_i"] +
         result["p100"]["final"]["morans_i"]) / 2 - paired_midpoint)))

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
    fig.suptitle("Representative paired run (median combined final Moran's I)",
                 fontsize=13, fontweight="bold")
    return fig


# =============================================================================
# Text interpretation
# =============================================================================

def bootstrap_ci_of_mean_difference(differences: np.ndarray,
                                    rng: np.random.Generator,
                                    n_boot: int = 3000) -> tuple[float, float]:
    """Non-parametric 95% bootstrap CI for the paired mean difference."""
    values = differences[~np.isnan(differences)]
    if len(values) == 0:
        return (float("nan"), float("nan"))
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
            f"{MEASURE_TITLES[measure]:<24}  FLAT {np.nanmean(flat):.3f} | P100 {np.nanmean(p100):.3f} "
            f"| paired difference {np.nanmean(difference):+.3f} "
            f"(95% bootstrap CI {low:+.3f} to {high:+.3f}; paired Cohen's d = {d:+.2f})"
        )

    flat_conv = result["flat"]["convergence_steps"]
    p100_conv = result["p100"]["convergence_steps"]
    flat_moves = result["flat"]["move_counts"]
    p100_moves = result["p100"]["move_counts"]
    flat_moves_h = result["flat"]["move_counts_h"]
    p100_moves_h = result["p100"]["move_counts_h"]
    flat_moves_m = result["flat"]["move_counts_m"]
    p100_moves_m = result["p100"]["move_counts_m"]
    lines += ["", "CONVERGENCE AND MOBILITY"]
    lines.append(
        f"FLAT: median convergence at step {np.median(flat_conv):.0f}; "
        f"mean moves per run {np.mean(flat_moves):.1f} (H: {np.mean(flat_moves_h):.1f}, M: {np.mean(flat_moves_m):.1f})."
    )
    lines.append(
        f"P100: median convergence at step {np.median(p100_conv):.0f}; "
        f"mean moves per run {np.mean(p100_moves):.1f} (H: {np.mean(p100_moves_h):.1f}, M: {np.mean(p100_moves_m):.1f})."
    )

    # Identify which segregation measures are significantly higher under FLAT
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
    fig1 = plot_trajectories(results, CFG)
    fig2 = plot_final_distributions(results, CFG)
    fig3 = plot_representative_boards(results, CFG)
    print("\n" + interpret_results(results, CFG))
    plt.show()
