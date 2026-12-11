"""Run the whole experiment:  python -m fraud.train  [--quick]"""
import argparse

from .pipeline import Experiment


def main():
    ap = argparse.ArgumentParser(description="Train and evaluate the fraud detection models.")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 8 epochs: a fast smoke test (do not report)")
    args = ap.parse_args()
    exp = Experiment(seeds=[42, 7] if args.quick else None, epochs=8 if args.quick else None)
    exp.run_all()


if __name__ == "__main__":
    main()
