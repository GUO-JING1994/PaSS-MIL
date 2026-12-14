#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert CLAM WSI patch H5 files into PyG graphs for PaSS-MIL.

Each stored graph preserves the H5 patch order as graph order. ``edge_index``
and real-patch anchor indices use that order, while every scan field is a
permutation such that ``x[scan_idx_*]`` is the corresponding Mamba sequence.
The converter supports resumable multi-process execution.
"""

import os
import sys
import glob
import time
import logging
import argparse
import multiprocessing as mp
import queue
from logging.handlers import QueueHandler, QueueListener
from typing import Tuple, Optional, Dict, List, Sequence
from datetime import datetime
import numpy as np
import h5py
import torch
from torch_geometric.data import Data
from scipy.spatial import KDTree
from hilbertcurve.hilbertcurve import HilbertCurve
import pandas as pd
from tqdm import tqdm

try:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.neighbors import NearestNeighbors
except ImportError:  # pragma: no cover - handled at runtime with a clear error.
    MiniBatchKMeans = None
    NearestNeighbors = None


SCAN_MODES = (
    'hilbert',
    'raster_lr',
    'raster_tb',
    'zigzag',
    'snake'
)

ANCHOR_MODES = ('none', 'cluster_medoid', 'random')
DEFAULT_ANCHOR_NUMS = (16, 32, 40, 48, 64, 80, 96, 128)


class H5ToPyGConverter:
    """Convert one WSI feature H5 file into an aligned PyG ``Data`` object."""

    def __init__(
        self,
        k_neighbors: int = 6,
        max_distance: Optional[float] = None,
        hilbert_n_iter: int = 10,
        hilbert_p: int = 10,
        coords_source: str = '20x',
        scan_mode: str = 'hilbert',
        anchor_mode: str = 'cluster_medoid',
        anchor_nums: Sequence[int] = DEFAULT_ANCHOR_NUMS,
        anchor_seed: int = 2026,
        anchor_feature_norm: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        """Initialize graph, scan-order, and anchor generation settings.

        ``scan_mode`` selects the compatibility field ``mamba_idx``. All
        available permutations are still stored as ``scan_idx_*`` so an
        evaluation can change scan order without changing graph topology.
        ``cluster_medoid`` anchors are graph-order indices of real patches,
        never synthetic centroid features.
        """
        if scan_mode not in SCAN_MODES:
            raise ValueError(f"scan_mode must be one of {SCAN_MODES}; got {scan_mode}")
        if anchor_mode not in ANCHOR_MODES:
            raise ValueError(f"anchor_mode must be one of {ANCHOR_MODES}; got {anchor_mode}")
        self.k_neighbors = k_neighbors
        self.max_distance = max_distance
        self.hilbert_n_iter = hilbert_n_iter
        self.hilbert_p = hilbert_p
        self.coords_source = coords_source
        self.scan_mode = scan_mode
        self.anchor_mode = anchor_mode
        self.anchor_nums = self._normalize_anchor_nums(anchor_nums)
        self.anchor_seed = int(anchor_seed)
        self.anchor_feature_norm = bool(anchor_feature_norm)
        self.logger = logger or logging.getLogger("h5_to_pyg")

    @staticmethod
    def _normalize_anchor_nums(anchor_nums: Sequence[int]) -> List[int]:
        out = sorted({int(k) for k in anchor_nums if int(k) > 0})
        if not out:
            raise ValueError("anchor_nums must contain at least one positive integer.")
        return out

    @staticmethod
    def parse_anchor_nums(anchor_nums_text: str) -> List[int]:
        values: List[int] = []
        for part in str(anchor_nums_text).split(','):
            token = part.strip()
            if not token:
                continue
            values.append(int(token))
        return H5ToPyGConverter._normalize_anchor_nums(values)

    def read_h5(self, h5_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read graph-order patch features ``[N,F]`` and coordinates ``[N,2]``.

        Coordinate source selection is intentionally resolved here so feature
        rows and coordinates remain aligned before any graph or scan index is
        generated.
        """
        def _squeeze_leading_dim(arr: np.ndarray) -> np.ndarray:
            if arr.ndim >= 1 and arr.shape[0] == 1:
                return arr.squeeze(axis=0)
            return arr

        with h5py.File(h5_path, 'r') as f:
            features = f['features'][()]
            features = _squeeze_leading_dim(features)

            coords = None
            if self.coords_source == '20x':
                if 'coords_patching' in f:
                    coords = _squeeze_leading_dim(f['coords_patching'][()])
                if coords is None or coords.ndim != 2 or coords.shape[0] != features.shape[0]:
                    coords = _squeeze_leading_dim(f['coords'][()])
            elif self.coords_source == '40x':
                coords = _squeeze_leading_dim(f['coords'][()])
            else:
                if 'coords_patching' in f:
                    coords_candidate = _squeeze_leading_dim(f['coords_patching'][()])
                    if coords_candidate.ndim == 2 and coords_candidate.shape[0] == features.shape[0]:
                        coords = coords_candidate

                if coords is None:
                    coords = _squeeze_leading_dim(f['coords'][()])

        if features.ndim != 2:
            raise ValueError(f"features must be 2-D [N,F], got {features.shape}")
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must be 2-D [N,2], got {coords.shape}")
        if coords.shape[0] != features.shape[0]:
            raise ValueError(
                f"features/coords row mismatch: {features.shape[0]} vs {coords.shape[0]}"
            )

        return features.astype(np.float32), coords.astype(np.float32)

    def build_knn_graph(
        self,
        coords: np.ndarray
    ) -> np.ndarray:
        """Build a directed region-level spatial KNN graph in graph order.

        ``coords`` has shape ``[N,2]`` and the returned ``edge_index`` has
        shape ``[2,E]``. Its node IDs index original H5 rows, so topology stays
        independent of the later Mamba scan permutation.
        """
        n_nodes = coords.shape[0]
        if n_nodes == 0:
            return np.zeros((2, 0), dtype=np.int64)

        # Build a KDTree in original graph-coordinate order.
        tree = KDTree(coords)

        # Query k neighbors plus self, clamped for very small slides.
        k_query = min(self.k_neighbors + 1, n_nodes)
        distances, neighbors = tree.query(coords, k=k_query)

        # SciPy returns 1-D arrays for k=1; normalize to [N,1].
        if k_query == 1:
            distances = distances[:, np.newaxis]
            neighbors = neighbors[:, np.newaxis]

        # Remove the self neighbor in the first column.
        neighbors = neighbors[:, 1:]
        distances = distances[:, 1:]

        # Keep only finite and in-range neighbors, optionally bounded by distance.
        valid_mask = np.isfinite(distances) & (neighbors >= 0) & (neighbors < n_nodes)
        if self.max_distance is not None:
            valid_mask &= distances <= self.max_distance

        # Build PyG edge_index.
        src_nodes = []
        dst_nodes = []

        for i in range(n_nodes):
            valid_neighbors = neighbors[i][valid_mask[i]]
            src_nodes.extend([i] * len(valid_neighbors))
            dst_nodes.extend(valid_neighbors)

        edge_index = np.array([src_nodes, dst_nodes], dtype=np.int64)

        return edge_index

    def compute_hilbert_order(self, coords: np.ndarray) -> np.ndarray:
        """Return a Hilbert permutation for the Mamba sequence.

        The returned ``order_idx`` is ``[N]`` and maps sequence positions to
        graph-order rows: ``features[order_idx]`` is the Mamba input sequence.
        The inverse alignment after Mamba is therefore performed with the same
        index mapping by the model.
        """
        # Normalize coordinates to the integer Hilbert grid [0, 2^p - 1].
        coords_min = coords.min(axis=0)
        coords_max = coords.max(axis=0)
        coords_range = coords_max - coords_min

        # Keep degenerate coordinate axes well-defined.
        coords_range[coords_range == 0] = 1

        # Normalize and map into Hilbert space.
        hilbert_size = 2 ** self.hilbert_p
        coords_normalized = (coords - coords_min) / coords_range
        coords_hilbert = (coords_normalized * (hilbert_size - 1)).astype(np.int64)

        # The current hilbertcurve API is HilbertCurve(p, n).
        hilbert_curve = HilbertCurve(
            p=self.hilbert_p,
            n=2  # Two-dimensional spatial coordinate system.
        )

        # Compute each location's Hilbert distance.
        hilbert_distances = []
        for coord in coords_hilbert:
            d = hilbert_curve.distance_from_point(coord.tolist())
            hilbert_distances.append(d)

        hilbert_distances = np.array(hilbert_distances)

        # Sort graph-order rows into sequence order.
        order_idx = np.argsort(hilbert_distances)

        return order_idx

    def _rank_coords(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map continuous coordinates to discrete x/y grid ranks."""
        if coords.shape[0] == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        coords_rounded = np.rint(coords)
        if np.allclose(coords, coords_rounded, atol=1e-3):
            coords_use = coords_rounded
        else:
            coords_use = coords

        x = coords_use[:, 0]
        y = coords_use[:, 1]
        unique_x = np.unique(x)
        unique_y = np.unique(y)

        x_rank = np.searchsorted(unique_x, x).astype(np.int64)
        y_rank = np.searchsorted(unique_y, y).astype(np.int64)
        return x_rank, y_rank

    def compute_raster_lr_order(self, coords: np.ndarray) -> np.ndarray:
        """Return row-major raster order, sorted by y then x."""
        x_rank, y_rank = self._rank_coords(coords)
        if x_rank.size == 0:
            return np.array([], dtype=np.int64)
        order_idx = np.lexsort((x_rank, y_rank))
        return order_idx

    def compute_raster_tb_order(self, coords: np.ndarray) -> np.ndarray:
        """Return column-major raster order, sorted by x then y."""
        x_rank, y_rank = self._rank_coords(coords)
        if x_rank.size == 0:
            return np.array([], dtype=np.int64)
        order_idx = np.lexsort((y_rank, x_rank))
        return order_idx

    def compute_snake_order(self, coords: np.ndarray) -> np.ndarray:
        """Return a snake scan that alternates direction on each row."""
        x_rank, y_rank = self._rank_coords(coords)
        if x_rank.size == 0:
            return np.array([], dtype=np.int64)

        order_idx: List[int] = []
        for row in np.unique(y_rank):
            row_indices = np.where(y_rank == row)[0]
            row_sorted = row_indices[np.argsort(x_rank[row_indices])]
            if row % 2 == 1:
                row_sorted = row_sorted[::-1]
            order_idx.extend(row_sorted.tolist())

        return np.array(order_idx, dtype=np.int64)

    def compute_zigzag_order(self, coords: np.ndarray) -> np.ndarray:
        """Return a zigzag scan that alternates direction on each diagonal."""
        x_rank, y_rank = self._rank_coords(coords)
        if x_rank.size == 0:
            return np.array([], dtype=np.int64)

        diag = x_rank + y_rank
        order_idx: List[int] = []
        for d in np.unique(diag):
            diag_indices = np.where(diag == d)[0]
            if d % 2 == 0:
                diag_sorted = diag_indices[np.argsort(x_rank[diag_indices])]
            else:
                diag_sorted = diag_indices[np.argsort(-x_rank[diag_indices])]
            order_idx.extend(diag_sorted.tolist())

        return np.array(order_idx, dtype=np.int64)

    def compute_all_scan_orders(self, coords: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate every supported graph-order-to-sequence permutation."""
        return {
            'hilbert': self.compute_hilbert_order(coords),
            'raster_lr': self.compute_raster_lr_order(coords),
            'raster_tb': self.compute_raster_tb_order(coords),
            'zigzag': self.compute_zigzag_order(coords),
            'snake': self.compute_snake_order(coords)
        }

    def normalize_coords(self, coords: np.ndarray) -> np.ndarray:
        """Normalize graph-order coordinates ``[N,2]`` independently to [0,1]."""
        coords_min = coords.min(axis=0)
        coords_max = coords.max(axis=0)
        coords_range = coords_max - coords_min
        coords_range[coords_range == 0] = 1

        coords_normalized = (coords - coords_min) / coords_range
        return coords_normalized.astype(np.float32)

    def _prepare_anchor_features(self, features: np.ndarray) -> np.ndarray:
        anchor_features = np.asarray(features, dtype=np.float32)
        if not self.anchor_feature_norm:
            return anchor_features

        anchor_features = anchor_features.copy()
        norms = np.linalg.norm(anchor_features, axis=1, keepdims=True)
        np.divide(
            anchor_features,
            np.maximum(norms, 1e-12),
            out=anchor_features,
        )
        return anchor_features

    def _compute_cluster_medoid_anchor_idx(
        self,
        anchor_features: np.ndarray,
        k: int,
        slide_id: str,
    ) -> np.ndarray:
        if MiniBatchKMeans is None or NearestNeighbors is None:
            raise ImportError(
                "anchor_mode=cluster_medoid requires scikit-learn. "
                "Install sklearn or use --anchor_mode none/random."
            )

        n_nodes = int(anchor_features.shape[0])
        if n_nodes <= 0:
            self.logger.warning(f"{slide_id}: no patches; cannot build anchor_idx_k{k}")
            return np.array([], dtype=np.int64)

        k_eff = min(int(k), n_nodes)
        if k_eff < k:
            self.logger.warning(
                f"{slide_id}: {n_nodes} patches is below anchor K={k}; "
                f"anchor_idx_k{k} falls back to {k_eff}"
            )

        batch_size = min(max(1024, k_eff * 16), n_nodes)
        kmeans = MiniBatchKMeans(
            n_clusters=k_eff,
            random_state=self.anchor_seed,
            batch_size=batch_size,
            n_init=3,
            reassignment_ratio=0.0,
        )
        kmeans.fit(anchor_features)

        candidate_count = min(max(16, k_eff), n_nodes)
        neighbors = NearestNeighbors(n_neighbors=candidate_count, metric='euclidean')
        neighbors.fit(anchor_features)
        _, candidate_idx = neighbors.kneighbors(kmeans.cluster_centers_, return_distance=True)

        selected: List[int] = []
        used = set()
        for row in candidate_idx:
            picked = None
            for idx in row:
                idx_int = int(idx)
                if idx_int not in used:
                    picked = idx_int
                    break
            if picked is not None:
                selected.append(picked)
                used.add(picked)

        if len(selected) < k_eff:
            self.logger.warning(
                f"{slide_id}: {k_eff - len(selected)} anchor_idx_k{k} centers map "
                "to duplicate patches; retaining unique medoid anchors."
            )

        return np.array(selected, dtype=np.int64)

    def _compute_random_anchor_idx(self, features: np.ndarray, k: int, slide_id: str) -> np.ndarray:
        n_nodes = int(features.shape[0])
        if n_nodes <= 0:
            self.logger.warning(f"{slide_id}: no patches; cannot build anchor_idx_k{k}")
            return np.array([], dtype=np.int64)

        k_eff = min(int(k), n_nodes)
        if k_eff < k:
            self.logger.warning(
                f"{slide_id}: {n_nodes} patches is below anchor K={k}; "
                f"anchor_idx_k{k} falls back to {k_eff}"
            )

        rng = np.random.default_rng(self.anchor_seed)
        return np.sort(rng.choice(n_nodes, size=k_eff, replace=False)).astype(np.int64)

    def compute_anchor_indices(self, features: np.ndarray, slide_id: str) -> Dict[int, np.ndarray]:
        """Return real-patch anchor indices in feature space, keyed by K.

        Only graph-order indices are stored. Training gathers the matching
        features as ``x[anchor_idx]`` to prevent stale duplicated features.
        """
        if self.anchor_mode == 'none':
            return {}

        anchor_indices: Dict[int, np.ndarray] = {}
        anchor_features = (
            self._prepare_anchor_features(features)
            if self.anchor_mode == 'cluster_medoid'
            else features
        )
        for k in self.anchor_nums:
            if self.anchor_mode == 'cluster_medoid':
                idx = self._compute_cluster_medoid_anchor_idx(anchor_features, k, slide_id)
            elif self.anchor_mode == 'random':
                idx = self._compute_random_anchor_idx(features, k, slide_id)
            else:
                raise ValueError(f"Unsupported anchor_mode: {self.anchor_mode}")
            anchor_indices[int(k)] = idx

        generated = ", ".join(
            f"k{k}:{len(idx)}" for k, idx in anchor_indices.items()
        )
        self.logger.info(f"{slide_id}: generated anchors ({self.anchor_mode}) -> {generated}")
        return anchor_indices

    def convert(
        self,
        h5_path: str,
        label: Optional[int] = None
    ) -> Data:
        """Read one slide, build its region graph, and package aligned PyG data.

        ``x``, ``edge_index``, ``pos``, and ``anchor_idx_k*`` remain in graph
        order. ``mamba_idx`` and every ``scan_idx_*`` field map sequence order
        back to those graph rows, allowing the model to reconstruct spatial
        alignment after bidirectional Mamba processing.
        """
        # Read graph-order H5 arrays.
        features, coords = self.read_h5(h5_path)

        # Build the region-level KNN graph.
        edge_index = self.build_knn_graph(coords)

        # Build every graph-order-to-sequence permutation.
        scan_orders = self.compute_all_scan_orders(coords)
        mamba_idx = scan_orders[self.scan_mode]

        # Normalize graph-order coordinates for model position inputs.
        pos = self.normalize_coords(coords)

        # Keep only real patch indices; feature lookup remains live at training time.
        slide_id = os.path.splitext(os.path.basename(h5_path))[0]
        anchor_indices = self.compute_anchor_indices(features, slide_id=slide_id)

        # Convert all graph-order arrays and permutations to tensors.
        x = torch.from_numpy(features)
        edge_index = torch.from_numpy(edge_index)
        pos = torch.from_numpy(pos)
        scan_tensors = {
            name: torch.from_numpy(idx).long()
            for name, idx in scan_orders.items()
        }
        mamba_idx = scan_tensors[self.scan_mode]

        if label is not None:
            y = torch.tensor([label], dtype=torch.long)
        else:
            y = None

        # Package a PyG object while preserving graph-order fields.
        data = Data(
            x=x,
            edge_index=edge_index,
            pos=pos,
            mamba_idx=mamba_idx,
            scan_idx_hilbert=scan_tensors['hilbert'],
            scan_idx_raster_lr=scan_tensors['raster_lr'],
            scan_idx_raster_tb=scan_tensors['raster_tb'],
            scan_idx_zigzag=scan_tensors['zigzag'],
            scan_idx_snake=scan_tensors['snake'],
            y=y
        )
        if anchor_indices:
            data.anchor_mode = self.anchor_mode
            data.anchor_feature_norm = bool(self.anchor_feature_norm)
            data.anchor_seed = int(self.anchor_seed)
            data.anchor_nums = torch.tensor(sorted(anchor_indices.keys()), dtype=torch.long)
            for k, idx in anchor_indices.items():
                setattr(data, f"anchor_idx_k{k}", torch.from_numpy(idx).long())

        return data

    def convert_and_save(
        self,
        h5_path: str,
        output_path: str,
        label: Optional[int] = None
    ) -> str:
        """Convert one H5 file and atomically save its PyG ``.pt`` artifact."""
        data = self.convert(h5_path, label)
        tmp_path = f"{output_path}.tmp"
        try:
            torch.save(data, tmp_path)
            os.replace(tmp_path, output_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return output_path


def load_labels(csv_path: str) -> Dict[str, int]:
    """Load a ``{slide_filename: integer_label}`` mapping from CSV."""
    df = pd.read_csv(csv_path, header=None, encoding='utf-8-sig')
    if df.shape[0] == 0:
        return {}

    first_row = df.iloc[0].astype(str).str.lower()
    if {'slide_id', 'filename', 'label'}.intersection(set(first_row.values)):
        df = df.iloc[1:].reset_index(drop=True)

    if df.shape[1] < 2:
        raise ValueError(f"CSV must have at least two columns: {csv_path}")

    df = df.iloc[:, :2]
    df.columns = ['filename', 'label']

    labels: Dict[str, int] = {}
    for _, row in df.iterrows():
        filename = str(row['filename']).strip()
        if filename == '' or filename.lower() == 'nan':
            continue

        raw_label = str(row['label']).strip()
        if raw_label == '' or raw_label.lower() == 'nan':
            continue

        try:
            label = int(raw_label)
        except (ValueError, TypeError):
            try:
                label = int(float(raw_label))
            except (ValueError, TypeError):
                continue

        if filename.endswith('.h5'):
            name_without_ext = os.path.splitext(filename)[0]
        else:
            name_without_ext = filename

        labels[name_without_ext] = label

    return labels


def get_pending_tasks(
    h5_dir: str,
    output_dir: str,
    labels: Dict[str, int],
    overwrite: bool = False,
    logger: Optional[logging.Logger] = None
) -> Tuple[List[Tuple[str, str, int]], int]:
    """Return pending conversion tasks and the count skipped for resumability."""
    if logger is None:
        logger = logging.getLogger("h5_to_pyg")

    h5_files = sorted(glob.glob(os.path.join(h5_dir, "*.h5")))
    tasks = []
    skipped = 0

    for h5_path in h5_files:
        filename = os.path.basename(h5_path)
        name_without_ext = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{name_without_ext}.pt")
        tmp_path = f"{output_path}.tmp"

        # Remove an interrupted atomic-write temporary artifact.
        if os.path.exists(tmp_path) and not os.path.exists(output_path):
            logger.warning(f"Removed stale temporary file: {tmp_path}")
            os.remove(tmp_path)

        # Skip already-converted slides unless explicitly overwritten.
        if not overwrite and os.path.exists(output_path):
            skipped += 1
            continue

        # Resolve the slide label.
        label = labels.get(name_without_ext)
        if label is None:
            logger.warning(f"Skipping {filename}: no label found in label CSV")
            continue

        tasks.append((h5_path, output_path, label))

    return tasks, skipped


def setup_worker_logger(log_queue: Optional[mp.Queue]) -> logging.Logger:
    """Configure worker logging, optionally forwarding records to a queue."""
    logger = logging.getLogger("h5_to_pyg")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    if log_queue is not None:
        logger.addHandler(QueueHandler(log_queue))
        logger.propagate = False
    else:
        logger.addHandler(logging.StreamHandler())
    return logger


def worker_process(
    task_queue: mp.Queue,
    device_id: Optional[int],
    k_neighbors: int,
    max_distance: Optional[float],
    hilbert_n_iter: int,
    hilbert_p: int,
    coords_source: str,
    scan_mode: str,
    anchor_mode: str,
    anchor_nums: Sequence[int],
    anchor_seed: int,
    anchor_feature_norm: bool,
    log_queue: Optional[mp.Queue],
    progress_queue: Optional[mp.Queue],
    result_queue: mp.Queue
):
    """Process conversion tasks on one visible GPU or CPU worker."""
    # Restrict this worker to its assigned CUDA device before Torch queries it.
    if device_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)

    logger = setup_worker_logger(log_queue)
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.set_device(0)
        logger.info(f"Worker uses GPU {device_id} (mapped to cuda:0)")
    else:
        logger.warning("CUDA is unavailable; using CPU mode")

    # Build one converter shared by this worker's tasks.
    converter = H5ToPyGConverter(
        k_neighbors=k_neighbors,
        max_distance=max_distance,
        hilbert_n_iter=hilbert_n_iter,
        hilbert_p=hilbert_p,
        coords_source=coords_source,
        scan_mode=scan_mode,
        anchor_mode=anchor_mode,
        anchor_nums=anchor_nums,
        anchor_seed=anchor_seed,
        anchor_feature_norm=anchor_feature_norm,
        logger=logger,
    )

    success_count = 0
    error_count = 0

    while True:
        task = task_queue.get()
        if task is None:
            break

        h5_path, output_path, label = task
        try:
            converter.convert_and_save(h5_path, output_path, label)
            success_count += 1
        except Exception as e:
            error_count += 1
            logger.error(f"Conversion failed for {h5_path}: {str(e)}")
        finally:
            if progress_queue is not None:
                progress_queue.put(1)

    result_queue.put({
        'device_id': device_id,
        'success': success_count,
        'error': error_count
    })

    if progress_queue is not None:
        progress_queue.put(None)


def setup_logging(log_dir: str) -> Tuple[logging.Logger, str, List[logging.Handler]]:
    """Create the parent logger, output file, and forwarding handlers."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"h5_to_pyg_{timestamp}.log")

    # Create a dedicated converter logger.
    logger = logging.getLogger("h5_to_pyg")
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers when this module is reused in-process.
    logger.handlers = []

    # File handler.
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)

    # Console handler.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Shared formatter.
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger, log_file, [file_handler, console_handler]


def save_config(config: dict, log_dir: str) -> str:
    """Persist the effective conversion configuration for reproduction."""
    config_file = os.path.join(log_dir, f"config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(config_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("H5ToPyG conversion configuration\n")
        f.write("=" * 60 + "\n\n")
        for key, value in config.items():
            f.write(f"{key}: {value}\n")
    return config_file


def main():
    """Run resumable multi-process H5-to-PyG conversion."""
    parser = argparse.ArgumentParser(description='H5-to-PyG graph conversion tool')

    # Path arguments.
    parser.add_argument('--h5_dir', type=str,
                        default=os.environ.get(
                            "PASSMIL_H5_DIR",
                            "data/features/example/h5_files",
                        ),
                        help='Directory containing H5 feature files')
    parser.add_argument('--output_dir', type=str,
                        default=os.environ.get("PASSMIL_PYG_OUTPUT_DIR", "data/pyg/example_pyg"),
                        help='Output directory for PyG .pt files')
    parser.add_argument('--csv_path', type=str,
                        default=os.environ.get(
                            "PASSMIL_LABEL_CSV",
                            "metadata/labels/classification/PANDA.csv",
                        ),
                        help='CSV file containing slide labels')
    parser.add_argument('--log_dir', type=str,
                        default=os.environ.get("PASSMIL_PREPROCESS_LOG_DIR", "outputs/preprocessing"),
                        help='Directory for conversion logs')

    parser.add_argument('--coords_source', type=str, default='20x',
                        choices=['20x', '40x', 'auto'],
                        help='Coordinate source: 20x=coords_patching, 40x=coords, auto=prefer valid 20x')

    # Graph-construction arguments.
    parser.add_argument('--k_neighbors', type=int, default=8,
                        help='Number of KNN neighbors')
    parser.add_argument('--max_distance', type=float, default=None,
                        help='Optional maximum edge distance')
    parser.add_argument('--hilbert_n_iter', type=int, default=10,
                        help='Reserved Hilbert iteration count')
    parser.add_argument('--hilbert_p', type=int, default=10,
                        help='Hilbert curve p parameter')

    parser.add_argument('--scan_mode', type=str, default='hilbert',
                        choices=SCAN_MODES,
                        help='Scan mode for mamba_idx; all scan permutations are stored')

    # Anchor arguments.
    parser.add_argument('--anchor_mode', type=str, default='cluster_medoid',
                        choices=ANCHOR_MODES,
                        help='Anchor mode: none, cluster_medoid real patches, or random real patches')
    parser.add_argument('--anchor_nums', type=str, default=','.join(str(k) for k in DEFAULT_ANCHOR_NUMS),
                        help='Comma-separated cached anchor K values, e.g. "16,32,40,48,64,80,96,128"')
    parser.add_argument('--anchor_seed', type=int, default=2026,
                        help='Random seed for anchor generation')
    parser.add_argument('--anchor_feature_norm', action=argparse.BooleanOptionalAction, default=True,
                        help='L2-normalize features before cluster-medoid anchors (enabled by default)')

    # Multi-GPU arguments.
    parser.add_argument('--gpu_ids', type=str, default='0',
                        help='Comma-separated GPU IDs, e.g. "0,1,2,3"')

    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing .pt files; default behavior resumes and skips them')

    args = parser.parse_args()
    args.anchor_nums = H5ToPyGConverter.parse_anchor_nums(args.anchor_nums)

    # Configure logging.
    logger, log_file, log_handlers = setup_logging(args.log_dir)
    ctx = mp.get_context('spawn')
    log_queue = ctx.Queue()
    log_listener = QueueListener(log_queue, *log_handlers, respect_handler_level=True)
    log_listener.start()

    # Record start time.
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("H5ToPyG conversion started")
    logger.info("=" * 60)

    # Load labels.
    logger.info(f"Loading label file: {args.csv_path}")
    labels = load_labels(args.csv_path)
    logger.info(f"Loaded {len(labels)} labels")

    # Create output directory.
    os.makedirs(args.output_dir, exist_ok=True)

    # Collect pending tasks for resumable processing.
    logger.info(f"Scanning H5 directory: {args.h5_dir}")
    tasks, skipped = get_pending_tasks(
        args.h5_dir,
        args.output_dir,
        labels,
        overwrite=args.overwrite,
        logger=logger
    )
    total_files = len(tasks) + skipped
    logger.info(f"Total files: {total_files}, already complete: {skipped}, pending: {len(tasks)}")

    if len(tasks) == 0:
        logger.info("All files are already processed; no conversion is needed")
        log_listener.stop()
        return

    # Save the effective configuration.
    config = {
        'started_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'h5_dir': args.h5_dir,
        'output_dir': args.output_dir,
        'label_csv': args.csv_path,
        'log_dir': args.log_dir,
        'total_files': total_files,
        'already_complete': skipped,
        'pending_files': len(tasks),
        'k_neighbors': args.k_neighbors,
        'max_distance': args.max_distance,
        'hilbert_n_iter': args.hilbert_n_iter,
        'hilbert_p': args.hilbert_p,
        'coords_source': args.coords_source,
        'scan_mode': args.scan_mode,
        'anchor_mode': args.anchor_mode,
        'anchor_nums': args.anchor_nums,
        'anchor_seed': args.anchor_seed,
        'anchor_feature_norm': args.anchor_feature_norm,
        'GPU IDs': args.gpu_ids,
        'overwrite': args.overwrite,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    }
    config_file = save_config(config, args.log_dir)
    logger.info(f"Saved configuration: {config_file}")

    # Parse GPU IDs.
    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',') if x.strip() != '']
    if len(gpu_ids) == 0:
        gpu_ids = [0]

    num_gpus = len(gpu_ids)
    logger.info(f"GPU workers: {num_gpus}, GPU IDs: {gpu_ids}")

    # Fall back to one CPU worker when CUDA is unavailable.
    if not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; falling back to CPU mode")
        num_gpus = 1
        gpu_ids = [None]

    # Queue tasks for multi-process execution.
    task_queue = ctx.Queue()
    progress_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for task in tasks:
        task_queue.put(task)
    for _ in range(num_gpus):
        task_queue.put(None)

    processes = []
    logger.info("Starting parallel conversion...")

    for i in range(num_gpus):
        device_id = gpu_ids[i]
        p = ctx.Process(
            target=worker_process,
            args=(
                task_queue,
                device_id,
                args.k_neighbors,
                args.max_distance,
                args.hilbert_n_iter,
                args.hilbert_p,
                args.coords_source,
                args.scan_mode,
                args.anchor_mode,
                args.anchor_nums,
                args.anchor_seed,
                args.anchor_feature_norm,
                log_queue,
                progress_queue,
                result_queue
            )
        )
        processes.append(p)
        p.start()
        logger.info(f"Started worker for GPU {device_id}")

    # Create a progress bar in the parent process.
    pbar = tqdm(total=len(tasks), desc="converting", unit="file")
    finished_workers = 0
    while finished_workers < num_gpus:
        try:
            msg = progress_queue.get(timeout=0.5)
        except queue.Empty:
            if all(not p.is_alive() for p in processes):
                break
            continue

        if msg is None:
            finished_workers += 1
        else:
            pbar.update(msg)

    pbar.close()

    # Wait for all workers.
    for p in processes:
        p.join()

    # Aggregate worker results.
    total_success = 0
    total_error = 0
    results_received = 0
    while results_received < num_gpus:
        try:
            result = result_queue.get(timeout=5)
        except queue.Empty:
            logger.error("Some worker results were not received; a process may have exited unexpectedly")
            break

        results_received += 1
        total_success += result['success']
        total_error += result['error']
        logger.info(f"GPU {result['device_id']}: succeeded={result['success']}, failed={result['error']}")

    # Record completion time.
    end_time = time.time()
    elapsed_time = end_time - start_time

    logger.info("=" * 60)
    logger.info("Conversion completed")
    logger.info(f"Processed files: {total_success + total_error}")
    logger.info(f"Succeeded: {total_success}, failed: {total_error}")
    logger.info(f"Elapsed: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    logger.info(f"Average throughput: {total_success/elapsed_time:.2f} files/second")
    logger.info(f"Log file: {log_file}")
    logger.info("=" * 60)

    # Save final conversion statistics.
    summary_file = os.path.join(args.log_dir, f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("H5ToPyG conversion summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"total_files: {total_files}\n")
        f.write(f"processed_this_run: {total_success + total_error}\n")
        f.write(f"succeeded: {total_success}\n")
        f.write(f"failed: {total_error}\n")
        f.write(f"skipped_existing: {skipped}\n")
        f.write(f"elapsed_seconds: {elapsed_time:.2f}\n")
        f.write(f"throughput_files_per_second: {total_success/elapsed_time:.2f}\n")
        f.write(f"gpu_ids: {gpu_ids}\n")
        f.write(f"anchor_mode: {args.anchor_mode}\n")
        f.write(f"anchor_nums: {args.anchor_nums}\n")
        f.write(f"anchor_seed: {args.anchor_seed}\n")
        f.write(f"anchor_feature_norm: {args.anchor_feature_norm}\n")

    log_listener.stop()


if __name__ == "__main__":
    main()
