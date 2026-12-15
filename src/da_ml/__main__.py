"""Command line: python -m da_ml {task1,task2,task3,task4,task5,all} [--fast]"""
from __future__ import annotations

import argparse

import pandas as pd

from . import data


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="da-ml", description="Run the DataArt ML practical tasks")
    parser.add_argument("task", choices=["task1", "task2", "task3", "task4", "task5", "all"])
    parser.add_argument("--fast", action="store_true", help="task 3 with tiny grids (a quick check)")
    args = parser.parse_args(argv)
    run = {args.task} if args.task != "all" else {"task1", "task2", "task3", "task4", "task5"}
    pd.set_option("display.width", 160)

    if run & {"task1", "task2", "task3"}:
        housing = data.load_housing()
    if "task1" in run:
        from .preprocessing import prepare_housing_dataset
        prepared = prepare_housing_dataset(housing)
        print(f"Task 1: housing_prepared.csv, {prepared.shape[0]} rows x {prepared.shape[1]} columns")
    if "task2" in run:
        from .regression import run_task2
        print("Task 2:\n", run_task2(housing).round(3).to_string(index=False))
    if "task3" in run:
        from .classification import run_task3
        res = run_task3(housing, fast=args.fast)
        print("Task 3 (CV on the training part):\n", res.table.round(3).to_string(index=False))
    if "task4" in run:
        from .spam import run_task4
        table, _ = run_task4(data.load_spam(), verbose=False)
        print("Task 4:\n", table.round(3).to_string(index=False))
    if "task5" in run:
        from .recommender import run_task5
        run_task5(data.load_movielens())


if __name__ == "__main__":
    main()
