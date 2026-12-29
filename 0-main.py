import argparse
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import laplacian, minimum_spanning_tree
from scipy.sparse.linalg import spsolve
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


EPS = 1e-12
DEFAULT_SEED = 42
MIN_LOG_AFFINITY = -25.0



def prepare_samples(x):
    return StandardScaler().fit_transform(_impute(x))


def _impute(x):
    array = np.asarray(x, dtype=float)
    if array.ndim != 2 or len(array) < 1 or array.shape[1] == 0:
        raise ValueError("X must contain at least one sample and one feature")
    if np.isinf(array).any():
        raise ValueError("X cannot contain infinity")
    return SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(array)



@dataclass(frozen=True)
class SplitRecord:
    members: int
    parent_radius: float
    child_distortion_ratio: float
    accepted: bool


@dataclass(frozen=True)
class GranularBalls:
    centers: np.ndarray
    radii: np.ndarray
    sizes: np.ndarray
    membership: np.ndarray
    growth: tuple[SplitRecord, ...]


def _row_squared(x):
    return np.einsum("ij,ij->i", x, x)


def _principal_axis(centered, rng):
    axis = rng.standard_normal(centered.shape[1])
    for _ in range(8):
        updated = centered.T @ (centered @ axis)
        norm = np.linalg.norm(updated)
        if norm == 0:
            return axis
        axis = updated / norm
    return axis


def _split_on_axis(centered, direction, total_distortion):
    members = len(centered)
    projected = centered @ direction
    order = np.argsort(projected, kind="stable")
    left_size = np.flatnonzero(np.diff(projected[order]) > 0) + 1
    if not len(left_size):
        return 1.0, -np.inf, order, 0
    right_size = members - left_size

    cumulative = centered[order]
    np.cumsum(cumulative, axis=0, out=cumulative)
    cumulative_squared = _row_squared(cumulative)[left_size - 1]
    gains = members * cumulative_squared / (left_size * right_size)
    ratios = np.maximum(0.0, 1.0 - gains / total_distortion)
    floor = 1.0 / (members - 1)
    improvements = 0.5 * members * np.log((1.0 + floor) / (ratios + floor))

    standard_error_cost = 0.5 * np.log(members / left_size + members / right_size)
    scores = improvements - standard_error_cost
    best = int(np.argmax(scores))
    return float(ratios[best]), float(scores[best]), order, int(left_size[best])


def _stopping_dimension(x):
    n, dimension = x.shape
    if dimension == 1:
        return 1.0
    gram = x.T @ x if dimension <= n else x @ x.T
    squared_frobenius = np.einsum("ij,ij->", gram, gram)
    if squared_frobenius <= 0.0:
        return float(dimension)
    effective = float(np.clip(np.trace(gram) ** 2 / squared_frobenius, 1, dimension))
    return float(np.sqrt(dimension * effective))


def grow_standardized(x, *, seed=DEFAULT_SEED):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite standardized feature matrix")
    n = len(x)
    rng = np.random.default_rng(seed)
    structure_cost = 0.5 * np.log1p(n / _stopping_dimension(x))
    pending = [np.arange(n)]
    leaves, history = [], []
    while pending:
        rows = pending.pop()
        points = x[rows]
        center = points.mean(axis=0)
        centered = points - center
        squared = _row_squared(centered)
        total_distortion = float(squared.sum())
        radius = np.sqrt(total_distortion / len(rows))
        floor = 1.0 / max(len(rows) - 1, 1)
        max_improvement = 0.5 * len(rows) * np.log1p(1 / floor)
        if total_distortion <= EPS or max_improvement <= structure_cost + np.log(2.0):
            leaves.append((rows, center, radius))
            history.append(SplitRecord(len(rows), radius, 1.0, False))
            continue
        direction = _principal_axis(centered, rng)
        ratio, score, order, cut = _split_on_axis(centered, direction, total_distortion)
        accepted = cut != 0 and score > structure_cost
        history.append(SplitRecord(len(rows), radius, ratio, accepted))
        if accepted:
            pending.append(rows[order[cut:]])
            pending.append(rows[order[:cut]])
        else:
            leaves.append((rows, center, radius))

    leaves.sort(key=lambda leaf: int(leaf[0].min()))
    membership = np.empty(n, dtype=np.intp)
    for i, (rows, _, _) in enumerate(leaves):
        membership[rows] = i
    return GranularBalls(
        centers=np.stack([leaf[1] for leaf in leaves]),
        radii=np.asarray([leaf[2] for leaf in leaves]),
        sizes=np.asarray([len(leaf[0]) for leaf in leaves]),
        membership=membership,
        growth=tuple(history),
    )


def grow_granular_balls(x, *, seed=DEFAULT_SEED, threads=1):
    with threadpool_limits(limits=threads):
        return grow_standardized(prepare_samples(x), seed=seed)


def clustering_scores(y, z):
    _, a = np.unique(np.asarray(y).astype(str), return_inverse=True)
    _, b = np.unique(z, return_inverse=True)
    table = np.zeros((a.max()+1, b.max()+1), dtype=int)
    np.add.at(table, (a, b), 1)
    r, c = linear_sum_assignment(-table)
    return dict(ACC=float(table[r, c].sum()/len(y)),
                ARI=float(adjusted_rand_score(a, b)),
                NMI=float(normalized_mutual_info_score(a, b)))


@dataclass(frozen=True)
class PeakSupportResult:
    labels: np.ndarray
    ball_labels: np.ndarray
    balls: GranularBalls
    log_density: np.ndarray
    peak_indices: np.ndarray
    peak_scores: np.ndarray
    peak_saddles: np.ndarray
    core_labels: np.ndarray
    ball_probabilities: np.ndarray
    neighbor_rank: int


def _ensure_ball_count(x, balls, n_clusters, seed):
    if len(balls.sizes) >= n_clusters:
        return balls

    order = np.argsort(balls.membership, kind="stable")
    leaves = list(np.split(order, np.cumsum(balls.sizes)[:-1]))
    random = np.random.default_rng(seed)
    history = list(balls.growth)
    squared_error = (balls.sizes * np.square(balls.radii)).tolist()
    while len(leaves) < n_clusters:
        i = int(np.argmax(squared_error))
        if squared_error[i] <= 0.0:
            raise ValueError("n_clusters exceeds the number of distinct feature vectors")
        rows = leaves[i]
        centered = x[rows] - x[rows].mean(axis=0)
        direction = _principal_axis(centered, random)
        ratio, _, order, cut = _split_on_axis(centered, direction, squared_error[i])
        if cut == 0:
            squared_error[i] = 0.0
            continue
        left, right = rows[order[:cut]], rows[order[cut:]]
        leaves[i] = left
        leaves.append(right)
        squared_error[i] = float(_row_squared(x[left] - x[left].mean(axis=0)).sum())
        squared_error.append(float(_row_squared(x[right] - x[right].mean(axis=0)).sum()))
        history.append(SplitRecord(len(rows), np.sqrt(_row_squared(centered).mean()), ratio, True))

    leaves.sort(key=lambda rows: int(rows.min()))
    membership = np.empty(len(x), dtype=np.intp)
    sizes = np.array([len(rows) for rows in leaves], dtype=np.intp)
    centers = np.stack([x[rows].mean(axis=0) for rows in leaves])
    radii = np.empty(len(leaves), dtype=float)
    for i, rows in enumerate(leaves):
        membership[rows] = i
        radii[i] = np.sqrt(_row_squared(x[rows] - centers[i]).mean())
    return GranularBalls(centers, radii, sizes, membership, tuple(history))


def _neighbor_rank(order):
    m = len(order)
    reached = np.zeros(m, dtype=bool)
    uncovered = m
    for rank, indices in enumerate(order.T, start=1):
        reached[indices] = True
        remaining = m - np.count_nonzero(reached)
        if remaining == 0 or remaining == uncovered:
            return rank
        uncovered = remaining
    return m - 1


def _ball_graph(balls):
    centers, radii = balls.centers, balls.radii
    m, d = centers.shape
    sizes = balls.sizes.astype(float)
    distance_sq = cdist(centers, centers, metric="sqeuclidean")
    np.fill_diagonal(distance_sq, np.inf)
    indices = np.arange(m)
    order = np.argsort(distance_sq, axis=1, kind="stable")[:, :-1]
    rank = _neighbor_rank(order)
    nearby = order[:, :rank]
    nearest_sq = np.maximum(distance_sq[indices, nearby[:, 0]], EPS)
    outer_sq = np.maximum(distance_sq[indices, nearby[:, -1]], EPS)
    scale_sq = np.sqrt(nearest_sq * outer_sq)

    neighbors = sparse.csr_matrix(
        (np.ones(m * rank), (indices.repeat(rank), nearby.ravel())), shape=(m, m)
    )
    np.fill_diagonal(distance_sq, 0.0)
    costs = np.maximum(distance_sq, EPS)
    np.fill_diagonal(costs, 0.0)
    tree = minimum_spanning_tree(sparse.csr_matrix(costs))
    undirected = neighbors.maximum(neighbors.T).maximum(tree.sign() + tree.T.sign())
    edges = sparse.triu(undirected, k=1, format="coo")
    start, end = edges.row, edges.col
    bandwidth = np.sqrt(scale_sq[start] * scale_sq[end])
    variance = np.square(radii) / d
    scale = bandwidth + 2.0 * (variance[start] + variance[end])
    log_kernel = -distance_sq[start, end] / scale - 0.5 * d * np.log(scale / bandwidth)
    log_kernel = np.maximum(log_kernel, MIN_LOG_AFFINITY)
    kernel = np.exp(log_kernel)

    support = sizes.copy()
    np.add.at(support, start, sizes[end] * kernel)
    np.add.at(support, end, sizes[start] * kernel)
    log_density = np.log(support) - np.log(outer_sq + np.square(radii))

    weights = kernel * sizes[start] * sizes[end]
    affinity = sparse.csr_matrix((weights, (start, end)), shape=(m, m))
    affinity = affinity + affinity.T
    levels = np.minimum(log_density[start], log_density[end]) + log_kernel
    return start, end, levels, affinity, log_density, rank


def _peak_support(start, end, levels, log_density, sizes):
    m = len(sizes)
    indices = np.arange(m)
    roots = indices.copy()
    mass = sizes.astype(float)
    mass_level_sum = mass * log_density
    ordered_peaks = np.lexsort((indices, -sizes, -log_density))
    density_order = np.argsort(ordered_peaks)
    scores = np.zeros(m)
    saddle = np.full(m, -np.inf)
    adjacency = [[] for _ in range(m)]
    for edge in np.argsort(-levels, kind="stable"):
        i, j = start[edge], end[edge]
        a, b = i, j
        while roots[a] != a:
            roots[a] = roots[roots[a]]
            a = roots[a]
        while roots[b] != b:
            roots[b] = roots[roots[b]]
            b = roots[b]
        if a == b:
            continue
        if density_order[a] > density_order[b]:
            a, b = b, a
        level = levels[edge]
        scores[b] = max(mass_level_sum[b] - mass[b] * level, 0.0)
        saddle[b] = level
        roots[b] = a
        mass[a] += mass[b]
        mass_level_sum[a] += mass[b] * level
        adjacency[i].append((j, level))
        adjacency[j].append((i, level))

    scores[ordered_peaks[0]] = np.inf
    return scores, saddle, adjacency


def _peak_cores(peaks, adjacency):
    m = len(adjacency)
    bottleneck = np.full((len(peaks), m), -np.inf)
    for pos, root in enumerate(peaks):
        pending = [(int(root), -1, np.inf)]
        while pending:
            i, previous, level = pending.pop()
            bottleneck[pos, i] = level
            for j, edge_level in adjacency[i]:
                if j != previous:
                    pending.append((j, i, min(level, edge_level)))

    rival = bottleneck[:, peaks].copy()
    np.fill_diagonal(rival, -np.inf)
    barrier = rival.max(axis=1)
    closest = bottleneck.argmax(axis=0)
    core = bottleneck[closest, np.arange(m)] > barrier[closest]
    anchors = np.where(core, closest, -1)
    anchors[peaks] = np.arange(len(peaks))
    return anchors


def _harmonic_probabilities(affinity, anchors, n_clusters):
    known = anchors >= 0
    unknown = ~known
    probabilities = np.zeros((len(anchors), n_clusters))
    probabilities[known, anchors[known]] = 1.0
    if np.any(unknown):
        graph_laplacian = laplacian(affinity).tocsr()
        block = graph_laplacian[unknown][:, unknown].tocsc()
        outgoing = affinity[unknown][:, known] @ probabilities[known]
        rest = spsolve(block, outgoing)
        if not np.isfinite(rest).all():
            raise RuntimeError("The harmonic propagation system did not produce finite values")
        np.clip(rest, 0.0, 1.0, out=rest)
        total = rest.sum(axis=1, keepdims=True)
        if np.any(total <= 0.0):
            raise RuntimeError("A boundary ball has no probability mass at the peak cores")
        probabilities[unknown] = rest / total
    return probabilities


def fit_principal_direction_dpc(x, n_clusters, *, seed=DEFAULT_SEED, threads=1):
    if isinstance(n_clusters, (bool, np.bool_)) or not isinstance(n_clusters, (int, np.integer)):
        raise ValueError("n_clusters must be a positive integer")
    with threadpool_limits(limits=threads):
        data = prepare_samples(x)
        if not 1 <= n_clusters <= len(data):
            raise ValueError("n_clusters must be between 1 and the sample count")
        balls = grow_standardized(data, seed=seed)
        balls = _ensure_ball_count(data, balls, n_clusters, seed)
        m = len(balls.sizes)
        if m == 1:
            density = np.zeros(1)
            scores, saddles = np.full(1, np.inf), np.full(1, -np.inf)
            peaks, core = np.zeros(1, dtype=np.intp), np.zeros(1, dtype=np.intp)
            rank = 0
            probabilities = np.ones((1, 1))
        else:
            i, j, levels, affinity, density, rank = _ball_graph(balls)
            scores, saddles, tree = _peak_support(i, j, levels, density, balls.sizes)
            peaks = np.argsort(-scores, kind="stable")[:n_clusters]
            core = _peak_cores(peaks, tree)
            probabilities = _harmonic_probabilities(affinity, core, n_clusters)
        ball_labels = probabilities.argmax(axis=1)
        return PeakSupportResult(ball_labels[balls.membership], ball_labels, balls, density,
                                 peaks, scores, saddles, core, probabilities, rank)


def _read_csv(source, *, header, label_column):
    import pandas as pd

    frame = pd.read_csv(source, header=header, encoding="utf-8-sig",
                        na_values=["?", "？"], low_memory=False)
    labels = None
    if label_column != "none":
        column = 0 if label_column == "first" else -1
        labels = frame.iloc[:, column].to_numpy()
        if pd.isna(labels).any():
            raise ValueError("The label column contains missing values")
        frame = frame.drop(columns=frame.columns[column])
    return frame.to_numpy(dtype=float), labels


def _run_fit(args):
    x, y = _read_csv(args.input, header=None if args.no_header else 0,
                     label_column=args.label_column)
    result = fit_principal_direction_dpc(x, args.clusters, seed=args.seed, threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "ball_id", "cluster"])
        writer.writerows(zip(range(len(x)), result.balls.membership, result.labels))
    print(f"{len(x)} samples, {len(result.balls.sizes)} balls, "
          f"{len(result.peak_indices)} clusters, {result.neighbor_rank} neighbors")
    if y is not None:
        for name, value in clustering_scores(y, result.labels).items():
            print(f"{name}={value:.6f}")


def _dataset_digest(x, labels):
    numerical = np.ascontiguousarray(x, dtype="<f8").copy()
    numerical[np.isnan(numerical)] = np.nan
    numerical[numerical == 0.0] = 0.0
    digest = hashlib.sha256(np.asarray(x.shape, dtype="<i8").tobytes())
    digest.update(numerical.tobytes())
    for label in labels.astype(str):
        encoded = label.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.digest()


def _run_benchmark(args):
    suites = [
        ("synthetic", args.synthetic, None, "first", 0.98),
        ("real", args.real, 0, "last", 0.85),
    ]
    if args.synthetic is None and args.real is None:
        raise ValueError("Provide --synthetic, --real, or both")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "suite", "dataset", "duplicate_of", "samples", "features", "K",
        "balls", "neighbor_rank", "ACC", "ARI", "NMI", "threshold", "passed",
        "elapsed_seconds", "error",
    ]
    failures = 0
    seen = {}
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for suite, path, header, label_column, threshold in suites:
            if path is None:
                continue
            passed = count = 0
            with ZipFile(path) as archive:
                items = sorted(name for name in archive.namelist()
                               if name.lower().endswith(".csv") and "__MACOSX/" not in name)
                if not items:
                    raise ValueError(f"No CSV datasets in {path.name}")
                for item in items:
                    name = Path(item).stem
                    row = dict(suite=suite, dataset=name, threshold=threshold)
                    try:
                        x, y = _read_csv(BytesIO(archive.read(item)), header=header,
                                         label_column=label_column)
                        digest = (suite, _dataset_digest(x, y))
                        if digest in seen:
                            previous = seen[digest]
                            row = dict(previous, dataset=name, duplicate_of=previous["dataset"])
                        else:
                            k = len(np.unique(y))
                            start = perf_counter()
                            result = fit_principal_direction_dpc(x, k, seed=args.seed,
                                                                 threads=args.threads)
                            elapsed = perf_counter() - start
                            metrics = clustering_scores(y, result.labels)
                            row.update(samples=len(x), features=x.shape[1], K=k,
                                       balls=len(result.balls.sizes),
                                       neighbor_rank=result.neighbor_rank,
                                       elapsed_seconds=elapsed, **metrics)
                            row["passed"] = metrics["ACC"] > threshold
                            seen[digest] = row.copy()
                            count += 1
                            passed += int(row["passed"])
                    except (ValueError, TypeError, RuntimeError) as error:
                        row["error"] = f"{type(error).__name__}: {error}"
                        failures += 1
                    writer.writerow(row)
                    print(f"{suite} {name}  ACC={row.get('ACC', float('nan')):.4f}"
                          f"  {row.get('error', '')}", flush=True)
            print(f"{suite}: {passed}/{count} unique datasets with ACC > {threshold:.2f}",
                  flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description='Granular-ball density-peak clustering by integrated peak support.\n\nFit with fit_principal_direction_dpc(X, n_clusters=K). X is a numerical\narray of shape (n_samples, n_features). The fit uses X and K. Peak indices\nrefer to balls, and ball probabilities are random-walk hitting probabilities.\n\nThe ball tree uses principal-direction bisection with a parent residual\nvariance pseudocount and an effective-dimension adjustment to the split cost.\nThe remaining steps use Gaussian ball affinity, integrated peak support and\nharmonic assignment from peak cores.\n\nDependencies: numpy, scipy, scikit-learn>=1.2, threadpoolctl.\nThe CSV command-line commands also require pandas.\n\n    python GB_IPS_revised.py fit toy.csv --no-header --label-column first --clusters 3\n    python GB_IPS_revised.py benchmark --synthetic data1.zip --real data2.zip\n\nMethod references:\n    Rodriguez and Laio (2014), Science, 10.1126/science.1242072.\n    Chazal et al. (2013), Journal of the ACM, 10.1145/2535927.\n    Zhu, Ghahramani and Lafferty (2003), ICML, pp. 912–919.\n',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="cluster one CSV")
    fit.add_argument("input", type=Path)
    fit.add_argument("--clusters", type=int, required=True)
    fit.add_argument("--no-header", action="store_true")
    fit.add_argument("--label-column", choices=("none", "first", "last"), default="none")
    fit.add_argument("--output", type=Path, default=Path("cluster_assignments.csv"))
    fit.set_defaults(run=_run_fit)
    bench = commands.add_parser("benchmark", help="evaluate the supplied ZIP archives")
    bench.add_argument("--synthetic", type=Path, help="headerless CSVs with labels first")
    bench.add_argument("--real", type=Path, help="headered CSVs with labels last")
    bench.add_argument("--output", type=Path, default=Path("benchmark_results.csv"))
    bench.set_defaults(run=_run_benchmark)
    for command in (fit, bench):
        command.add_argument("--seed", type=int, default=DEFAULT_SEED)
        command.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
