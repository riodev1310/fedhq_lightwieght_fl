# FedHQ Project

This folder is runnable as a project root.

```bash
cd fed_hq_project
python -m runner.run_experiment --num-clients 10 --strategy-mode fedhq_fine --rounds 50
```

Install dependencies from this folder:

```bash
python -m pip install -r requirements.txt
```

Or install the local package in editable mode:

```bash
python -m pip install -e ".[dev]"
fedhq-run --num-clients 10 --strategy-mode fedhq_fine --rounds 50
```

FedHQ is a global-model FL method with hybrid runtime quantization. Clients use
either `PTQ` or `QAT`, upload INT8 communication payloads, and the server
dequantizes and aggregates them with sample-weighted FedAvg. Evaluation happens
on the server aggregated global model after each round.

## Data Split Protocol

FedHQ follows the shared benchmark protocol:

1. Split the raw dataset into deterministic global train/test first.
2. Partition only the global train set into non-IID client train sets.
3. Train each client only on its `client_train` shard.
4. After every server aggregation round, evaluate the aggregated server model
   once on the same global held-out test set.

Generated split/partition artifacts are saved under:

```text
outputs/fed_hq/distribution/seed_<seed>/test_ratio_<ratio>/dirichlet_alpha_<alpha>/clients_<N>/
```

To reuse an existing shared distribution:

```bash
python -m runner.run_experiment \
  --num-clients 10 \
  --strategy-mode fedhq_fine \
  --rounds 50 \
  --distribution-dir outputs/distribution/seed_42/test_ratio_0.20/dirichlet_alpha_0.5/clients_10
```

## Resume

FedHQ saves a server checkpoint after each completed round:

```text
outputs/fed_hq/checkpoints/<strategy_mode>/clients_<N>/round_<RRR>_server.pt
```

If a run stops after `Finished round 025`, continue from round 26 with:

```bash
python -m runner.run_experiment \
  --num-clients 10 \
  --strategy-mode fedhq_fine \
  --rounds 50 \
  --resume-from-round 25 \
  --distribution-dir outputs/fed_hq/distribution/seed_42/test_ratio_0.20/dirichlet_alpha_0.5/clients_10 \
  --output-dir outputs/fed_hq
```

Resume requires the same scenario, seed, training settings, model settings, and
current data protocol. Metrics and round artifacts after the resume round are
pruned before new records are appended.

The default dataset path is `./datasets/road_multi_label.csv`; when running
from this folder, path resolution also checks the parent repository folder.
