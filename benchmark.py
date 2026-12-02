"""Compare NumPy and scikit-learn k-NN on the same held-out digits."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from evaluate import SEED, digits_partition, evaluate
from knn import KNearestNeighbors


def compare(repeats: int) -> dict:
    train_x, test_x, train_y, test_y = digits_partition()
    with TemporaryDirectory() as scratch:
        selection = evaluate(None, Path(scratch))["selection"]
    k, weights = selection["k"], selection["weights"]
    models = {
        "numpy": KNearestNeighbors(k=k, weights=weights),
        "scikit_learn": KNeighborsClassifier(n_neighbors=k, weights=weights, metric="manhattan", algorithm="brute", n_jobs=1),
    }
    rows = []
    for size in (100, 500, len(train_y)):
        sample_x, sample_y = train_x, train_y
        if size < len(train_y):
            sample_x, _, sample_y, _ = train_test_split(
                train_x, train_y, train_size=size, random_state=SEED, stratify=train_y,
            )
        metrics, predictions = {}, {}
        for name, model in models.items():
            model.fit(sample_x, sample_y)
            prediction = model.predict(test_x)
            elapsed = []
            for _ in range(repeats):
                start = perf_counter()
                model.predict(test_x)
                elapsed.append((perf_counter() - start) * 1000)
            predictions[name] = prediction
            metrics[name] = {
                "accuracy": float(accuracy_score(test_y, prediction)),
                "macro_f1": float(f1_score(test_y, prediction, average="macro")),
                "median_predict_ms": round(median(elapsed), 3),
            }
        rows.append({
            "fit_examples": size,
            "different_predictions": int(np.count_nonzero(predictions["numpy"] != predictions["scikit_learn"])),
            **metrics,
        })

    samples = np.array([[0.0], [2.0], [2.0]])
    labels = np.array([1, 0, 1])
    edge_cases = []
    for name, k, weights, query in (
        ("equal distance at k boundary", 1, "uniform", [[1.0]]),
        ("duplicate exact matches", 3, "distance", [[2.0]]),
    ):
        custom = KNearestNeighbors(k=k, weights=weights).fit(samples, labels)
        reference = KNeighborsClassifier(n_neighbors=k, weights=weights, metric="manhattan", algorithm="brute")
        reference.fit(samples, labels)
        edge_cases.append({
            "case": name, "k": k, "weights": weights, "query": query[0][0],
            "numpy_prediction": int(custom.predict(query)[0]),
            "scikit_learn_prediction": int(reference.predict(query)[0]),
        })
    return {
        "python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "test_examples": len(test_y), "seed": SEED, "selection": selection, "timed_repeats": repeats,
        "results": rows, "edge_case_samples": samples.ravel().tolist(),
        "edge_case_labels": labels.tolist(), "edge_cases": edge_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with threadpool_limits(limits=1):
        print(json.dumps(compare(args.repeats), indent=2))


if __name__ == "__main__":
    main()
