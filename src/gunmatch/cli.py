import argparse


def main():
    p = argparse.ArgumentParser(prog="gunmatch")
    sub = p.add_subparsers(dest="cmd", required=True)
    cmds = [("synth", "generate synthetic guns and scans"),
            ("manifest", "build and validate the Weller manifest"),
            ("sheet", "contact sheet of raw scans with mask outline"),
            ("clean", "clean scans and cache .npy"),
            ("cleansheet", "contact sheet of cleaned scans, one row per gun"),
            ("baseline", "rotation-correlation scores (synthetic)"),
            ("baseline-real", "masked rotation baseline on the real scans"),
            ("train", "train the Siamese network"),
            ("eval", "AUC, hard subset, bootstrap CIs")]
    for name, h in cmds:
        sp = sub.add_parser(name, help=h)
        if name == "baseline":
            sp.add_argument("--manifest")
            sp.add_argument("--out")
        if name == "baseline-real":
            sp.add_argument("--n-diff", type=int, default=800)
            sp.add_argument("--limit", type=int, default=0)
            sp.add_argument("--workers", type=int, default=4)
            sp.add_argument("--mask-control", action="store_true")
            sp.add_argument("--min-frac", type=float, default=0.4)
            sp.add_argument("--out")
    args = p.parse_args()

    if args.cmd == "synth":
        from gunmatch.synthetic import make_dataset; make_dataset()
    elif args.cmd == "manifest":
        from gunmatch.manifest import build; build()
    elif args.cmd == "sheet":
        from gunmatch.viz import contact_sheet; contact_sheet()
    elif args.cmd == "clean":
        from gunmatch.clean import run; run()
    elif args.cmd == "cleansheet":
        from gunmatch.viz import clean_sheet; clean_sheet()
    elif args.cmd == "baseline":
        from gunmatch.baseline import run
        run(**{k: v for k, v in (("manifest", args.manifest), ("out", args.out)) if v})
    elif args.cmd == "baseline-real":
        from gunmatch.baseline import run_real
        run_real(n_diff=args.n_diff, limit=args.limit, workers=args.workers,
                 mask_control=args.mask_control, min_frac=args.min_frac,
                 **({"out": args.out} if args.out else {}))
    elif args.cmd == "train":
        from gunmatch.train import run; run()
    elif args.cmd == "eval":
        from gunmatch.evaluate import run; run()


if __name__ == "__main__":
    main()