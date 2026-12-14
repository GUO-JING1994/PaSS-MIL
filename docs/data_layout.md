# Data and Graph Layout

`preprocessing/h5_to_pyg.py` reads one CLAM-style H5 file per slide. Patch
features must preserve the same row order as their coordinates. The converter
builds a directed region-level KNN graph from patch coordinates and stores it as
`edge_index` with shape `[2, E]`.

The generated PyG object stores graph-order patch features, coordinates, KNN
edges, and scan permutations. `mamba_idx` maps graph order to the active scan
order; `scan_idx_hilbert`, `scan_idx_raster_lr`, `scan_idx_raster_tb`,
`scan_idx_snake`, and `scan_idx_zigzag` store all supported alternatives.
Features, coordinates, and structural signals must use the same permutation.

For `cluster_medoid` anchors, `anchor_idx_k<K>` is a vector of graph-order
indices selecting real patch features. The Structural Signal Estimator uses
region-level GAT context and slide-level cross-attention over those anchors.

Dataset labels are under `metadata/labels/`, and the final fold memberships
are under `metadata/splits/`. The training resolver intersects label
identifiers with available PyG files. `stratified_group` uses the TCGA patient
identifier in slide names to avoid patient leakage. For survival, time-bin
boundaries are fitted from uncensored training samples inside each fold, and
the split strata combine the time-bin label with censorship.
