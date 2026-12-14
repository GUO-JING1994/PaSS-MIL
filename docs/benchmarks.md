# Benchmark Protocol

`scripts/run_benchmarks.py` launches isolated five-fold training jobs from
`configs/benchmark_config.yaml`. The benchmark configuration records the final
model-specific overrides used for the paper baselines.

```bash
export PASSMIL_DATA_ROOT=/path/to/pyg
export PASSMIL_BENCHMARK_ROOT=outputs/benchmarks
bash scripts/run_benchmarks.sh configs/benchmark_config.yaml
```

The scheduler uses `train.py`, saves fold summaries, and runs
`scripts/aggregate_benchmark_results.py` after successful jobs. Optional
MambaMIL and 2DMambaMIL baselines need their upstream source checkout in
`third_party/` or `PASSMIL_THIRD_PARTY_DIR`; see `third_party/LICENSES.md`.
