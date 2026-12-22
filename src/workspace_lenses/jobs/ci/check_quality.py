"""Check a gpu-quality run's `jpp evaluate` scores (macro pass@k, item-weighted).

Our lenses must beat the logit lens by the margins below, and each must score within TOLERANCE
of the published Neuronpedia lens of the same kind. The margins are about half of what our
Qwen2.5-1.5B-Instruct run measured (2026-12): logit 0.346 pass@10; J-Lens +0.020,
R-Lens +0.109, J++ +0.181; ours vs published within 0.021.
"""

import csv
import sys

MARGIN_OVER_LOGIT_AT_10 = {"our_jlens": 0.0, "our_rlens": 0.05, "our_jpp": 0.09}
TOLERANCE = 0.04


def main(path: str) -> None:
    score = {
        (row["lens"], int(row["k"])): float(row["pass_at_k"])
        for row in csv.DictReader(open(path))
        if row["eval"] == "macro" and row["weighting"] == "item"
    }
    failures = []
    print(f"{'lens':10s} {'pass@1':>7s} {'pass@10':>8s}")
    for lens in ["logit", "our_jlens", "pub_jlens", "our_rlens", "pub_rlens", "our_jpp", "pub_jpp"]:
        print(f"{lens:10s} {score[(lens, 1)]:7.3f} {score[(lens, 10)]:8.3f}")
    for lens, margin in MARGIN_OVER_LOGIT_AT_10.items():
        gain = score[(lens, 10)] - score[("logit", 10)]
        if gain < margin:
            failures.append(
                f"{lens} beats the logit lens by {gain:+.3f} at pass@10 (needs {margin:+.3f})"
            )
        published = lens.replace("our_", "pub_")
        for k in (1, 10):
            gap = abs(score[(lens, k)] - score[(published, k)])
            if gap > TOLERANCE:
                failures.append(
                    f"{lens} is {gap:.3f} from {published} at pass@{k} (allowed {TOLERANCE})"
                )
    if failures:
        raise SystemExit("quality check failed:\n  " + "\n  ".join(failures))
    print("quality check passed")


if __name__ == "__main__":
    main(sys.argv[1])
