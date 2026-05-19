from __future__ import annotations

from typing import Any

import numpy as np


def dirichlet_partition_indices(labels: np.ndarray, num_clients: int, alpha: float = 0.5, random_state: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels)
    clients: list[list[int]] = [[] for _ in range(num_clients)]
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        prop = rng.dirichlet(np.repeat(alpha, num_clients))
        cuts = (np.cumsum(prop) * len(idx)).astype(int)[:-1]
        for cid, split in enumerate(np.split(idx, cuts)):
            clients[cid].extend(split.astype(int).tolist())
    out = [np.array(c, dtype=np.int64) for c in clients]
    for arr in out:
        rng.shuffle(arr)
    return out


def compute_partition_integrity(partition: list[np.ndarray], n_total: int) -> dict[str, int | bool]:
    flat = np.concatenate(partition) if partition else np.array([], dtype=np.int64)
    uniq = np.unique(flat)
    return {
        "total_indices": int(len(flat)),
        "unique_indices": int(len(uniq)),
        "covers_all": bool(len(flat) == n_total and len(uniq) == n_total),
        "duplicate_count": int(len(flat) - len(uniq)),
    }


def _enforce_min_samples(partition: list[np.ndarray], min_samples: int, random_state: int) -> tuple[list[np.ndarray], list[int]]:
    rng = np.random.default_rng(random_state)
    clients = [arr.astype(np.int64).tolist() for arr in partition]
    repaired: list[int] = []
    for cid, bucket in enumerate(clients):
        while len(bucket) < min_samples:
            sizes = np.array([len(c) for c in clients], dtype=np.int64)
            donors = np.where(sizes > min_samples)[0]
            if len(donors) == 0:
                raise ValueError("Not enough samples to satisfy min_client_samples for all clients.")
            donor = int(donors[np.argmax(sizes[donors])])
            pos = int(rng.integers(0, len(clients[donor])))
            bucket.append(int(clients[donor].pop(pos)))
            if cid not in repaired:
                repaired.append(cid)
    out = [np.array(c, dtype=np.int64) for c in clients]
    for arr in out:
        rng.shuffle(arr)
    return out, repaired


def _rebalance(partition: list[np.ndarray], labels: np.ndarray, tolerance_ratio: float, random_state: int, max_iter: int = 4000) -> list[np.ndarray]:
    rng = np.random.default_rng(random_state)
    original = np.concatenate(partition) if partition else np.array([], dtype=np.int64)
    original_set = set(original.tolist())
    clients = [arr.astype(np.int64).tolist() for arr in partition]
    if not clients:
        return []
    target = int(round(sum(len(c) for c in clients) / len(clients)))
    tol = max(1, int(target * tolerance_ratio))
    global_labels = set(np.unique(labels).tolist())

    def labelset(bucket: list[int]) -> set[int]:
        return set(labels[np.array(bucket, dtype=np.int64)].tolist()) if bucket else set()

    for _ in range(max_iter):
        sizes = np.array([len(c) for c in clients], dtype=np.int64)
        donor = int(np.argmax(sizes))
        recv = int(np.argmin(sizes))
        if sizes[donor] - sizes[recv] <= tol:
            break
        missing = global_labels - labelset(clients[recv])
        pool = clients[donor]
        preferred = [ix for ix in pool if labels[ix] in missing]
        cand = preferred if preferred else pool
        move_n = min(max(1, (sizes[donor] - sizes[recv]) // 2), len(cand))
        picked = set(int(x) for x in rng.choice(cand, size=move_n, replace=False).tolist())
        clients[donor] = [ix for ix in pool if ix not in picked]
        clients[recv].extend(picked)

    out = [np.array(c, dtype=np.int64) for c in clients]
    flat = np.concatenate(out) if out else np.array([], dtype=np.int64)
    if set(flat.tolist()) != original_set or len(flat) != len(original):
        raise RuntimeError("Data loss or duplication detected in rebalance.")
    for arr in out:
        rng.shuffle(arr)
    return out


def build_partition_with_retry(labels: np.ndarray, num_clients: int, cfg, seed: int) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    n_total = len(labels)
    for attempt in range(cfg.partition.partition_retry_attempts):
        attempt_seed = int(seed + num_clients * 1000 + attempt)
        raw = dirichlet_partition_indices(labels, num_clients, cfg.partition.dirichlet_alpha, attempt_seed)
        try:
            valid, repaired = _enforce_min_samples(raw, cfg.partition.min_client_samples, attempt_seed)
            balanced = _rebalance(valid, labels, cfg.partition.rebalance_tolerance_ratio, attempt_seed)
        except ValueError:
            continue
        integrity = compute_partition_integrity(balanced, n_total)
        if integrity["covers_all"] and integrity["duplicate_count"] == 0:
            best = {"partition": balanced, "integrity": integrity, "repaired_clients": repaired, "seed": attempt_seed, "attempt": attempt}
            break
    if best is None:
        raise RuntimeError(f"Cannot produce valid partition for {num_clients} clients")
    return best
