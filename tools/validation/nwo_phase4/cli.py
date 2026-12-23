"""CLI entry point for Phase 4 iNWO studies (M2/M3, M4 closed-loop, M5 Fe20 vs NES)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.validation.nwo_phase4.studies import run_m2_m3_w9, run_m4_closed_loop, run_m5_fe20_dev


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 iNWO validation and benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p23 = sub.add_parser("m2-m3", help="Run W9 M2 (correction learning) and M3 (stochastic ratio)")
    p23.add_argument("--w9-dir", type=Path, required=True)
    p23.add_argument("--out-dir", type=Path, required=True)
    p23.add_argument("--fci-json", type=Path, default=None)
    p23.add_argument("--device", type=str, default="cuda")

    p4 = sub.add_parser("m4", help="Run M4 closed-loop restart (W9 exact/MC + W23 non-enumerative)")
    p4.add_argument("--w9-dir", type=Path, required=True)
    p4.add_argument("--w23-dir", type=Path, required=True)
    p4.add_argument("--out-dir", type=Path, required=True)
    p4.add_argument("--w9-fci-json", type=Path, default=None)
    p4.add_argument("--device", type=str, default="cuda")

    p5 = sub.add_parser("m5", help="Run M5 Fe20 cold-start iNWO vs native NES matched wallclock")
    p5.add_argument("--fe20-dir", type=Path, required=True)
    p5.add_argument("--out-dir", type=Path, required=True)
    p5.add_argument("--seeds", type=int, nargs="+", default=[811, 823])
    p5.add_argument("--wall-budget-s", type=float, default=1200.0)
    p5.add_argument("--dmrg-json", type=Path, default=None)
    p5.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args(argv)
    if args.cmd == "m2-m3":
        res = run_m2_m3_w9(args.w9_dir, args.out_dir, fci_json=args.fci_json, device=args.device)
        print(json.dumps({"cmd": "m2-m3", "n_m2": len(res["M2"]), "n_m3": len(res["M3"])}))
    elif args.cmd == "m4":
        res = run_m4_closed_loop(
            args.w9_dir,
            args.w23_dir,
            args.out_dir,
            w9_fci_json=args.w9_fci_json,
            device=args.device,
        )
        print(json.dumps({"cmd": "m4", "tracks": list(res.keys())}))
    elif args.cmd == "m5":
        res = run_m5_fe20_dev(
            args.fe20_dir,
            args.out_dir,
            seeds=tuple(args.seeds),
            wall_budget_s=args.wall_budget_s,
            dmrg_json=args.dmrg_json,
            device=args.device,
        )
        print(json.dumps({"cmd": "m5", "n_pairs": len(res["pairs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
