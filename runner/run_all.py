from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from ._bootstrap import ensure_project_imports

ensure_project_imports()

from config.runtime_config import load_config, str_to_bool
from federated import FedHQExperiment
from utils.serialization import to_jsonable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FedHQ for 10, 20, and 50 clients.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--strategy-mode", choices=["fedhq_fine", "fedhq_coarse", "all_ptq", "all_qat"], default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--resume-from-round", type=int, default=None, help="Resume each scenario from this completed server checkpoint round.")
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--distribution-dir", default=None, help="Optional distribution directory; clients_N subfolders are used when present.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--eval-every-round", type=str_to_bool, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    base = load_config(args.config)
    summaries = {}
    for n in [10, 20, 50]:
        cfg = copy.deepcopy(base)
        cfg.experiment.num_clients = n
        if args.strategy_mode is not None:
            cfg.experiment.strategy_mode = args.strategy_mode
        if args.rounds is not None:
            cfg.experiment.rounds = args.rounds
        if args.resume_from_round is not None:
            cfg.experiment.resume_from_round = args.resume_from_round
        if args.local_epochs is not None:
            cfg.training.local_epochs = args.local_epochs
        if args.max_samples is not None:
            cfg.data.max_samples = args.max_samples
        if args.num_workers is not None:
            cfg.data.num_workers = args.num_workers
        if args.test_ratio is not None:
            cfg.data.test_ratio = float(args.test_ratio)
        if args.distribution_dir is not None:
            distribution_dir = Path(args.distribution_dir)
            scenario_dir = distribution_dir / f"clients_{n}"
            cfg.data.distribution_dir = str(scenario_dir if scenario_dir.exists() else distribution_dir)
        if args.output_dir is not None:
            cfg.outputs.output_dir = args.output_dir
        if args.device is not None:
            cfg.experiment.device = args.device
        if args.eval_every_round is not None:
            cfg.evaluation.eval_every_round = args.eval_every_round
        cfg.validate()
        summaries[n] = FedHQExperiment(cfg).run()
    print(json.dumps(to_jsonable(summaries), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
