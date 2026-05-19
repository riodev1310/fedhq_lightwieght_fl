from __future__ import annotations

import argparse
import json

from ._bootstrap import ensure_project_imports

ensure_project_imports()

from config.runtime_config import build_config_from_args, str_to_bool
from federated import FedHQExperiment
from utils.serialization import to_jsonable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one FedHQ federated quantization scenario.")
    parser.add_argument("--config", default=None, help="Path to YAML config.")
    parser.add_argument("--num-clients", type=int, choices=[10, 20, 50], default=None)
    parser.add_argument("--strategy-mode", choices=["fedhq_fine", "fedhq_coarse", "all_ptq", "all_qat"], default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--resume-from-round", type=int, default=None, help="Resume from a completed server checkpoint at this round.")
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--client-fraction", type=float, default=None)
    parser.add_argument("--save-every-round", type=str_to_bool, default=None)
    parser.add_argument("--eval-every-round", type=str_to_bool, default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--distribution-dir", default=None, help="Optional existing split/partition artifact directory to reuse.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--min-client-samples", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = build_config_from_args(args)
    summary = FedHQExperiment(cfg).run()
    print(json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
