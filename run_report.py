"""
Run all report outputs for submission.py (Variant B).

    python run_report.py

Prints the numbers used in the written report and writes plots under plots/.
"""

import csv
import os
import random

import numpy as np

import submission
from util import plot_annotator_cpts, plot_label_cpt

PART_LINE = "=" * 70


def cpt_of(network, name):
    """Return the conditional_prob_table of a node by name."""
    return next(n for n in network.nodes if n.name == name).conditional_prob_table


def print_part_header(title):
    print()
    print(PART_LINE)
    print(title)
    print(PART_LINE)


def run_part_2d():
    print_part_header("PART 2d — Forward sample (mutation_rate=0.1, genome_length=10, seed=123)")
    np.random.seed(123)
    random.seed(123)
    net = submission.initialize_phylogenetic_tree(0.1, genome_length=10)
    sample = submission.forward_sampling(net)
    order = ["Thomas bayus", "Aryamus bayus", "Humblus studentus", "Kenius bayus"]
    for name in order:
        seq = "".join(sample[name])
        print(f"  {name:20s}: {seq}")
    jp = submission.compute_joint_probability(net, sample)
    print(f"  Joint probability of this assignment: {jp:.6e}")


def run_part_2g():
    print_part_header("PART 2g — P(Thomas bayus = AAAC | Kenius bayus = AAAA)")
    print("  Settings: mutation_rate=0.1, genome_length=4, seed=0")
    target = "Thomas bayus"
    target_val = tuple("AAAC")
    evidence = {"Kenius bayus": list("AAAA")}

    def estimate(d):
        return d.get(target_val, 0.0)

    for steps, label in [(100, "Rejection sampling, 100  steps"),
                         (10000, "Rejection sampling, 10000 steps")]:
        np.random.seed(0)
        random.seed(0)
        net = submission.initialize_phylogenetic_tree(0.1, genome_length=4)
        post = submission.rejection_sampling(net, target, evidence, steps)
        print(f"  {label}: {estimate(post):.4f}")

    for steps, label in [(100, "Gibbs sampling,     100  iter "),
                         (10000, "Gibbs sampling,     10000 iter")]:
        np.random.seed(0)
        random.seed(0)
        net = submission.initialize_phylogenetic_tree(0.1, genome_length=4)
        post = submission.gibbs_sampling(net, target, evidence, steps)
        print(f"  {label}: {estimate(post):.4f}")

    mu = 0.1
    p_a = (1 - mu) ** 2 + 3 * (mu / 3) ** 2
    p_not_a = 2 * (1 - mu) * (mu / 3) + 2 * (mu / 3) ** 2
    exact = (p_a ** 3) * p_not_a
    print(f"  Exact (analytical)             : {exact:.4f}")
    print(f"    [per-position p_a = {p_a:.4f}, p_not_a = {p_not_a:.4f}]")


def run_part_3():
    print_part_header("PART 3f/3g — MLE on data/annotations.csv (lambda=1)")
    data = []
    with open("data/annotations.csv", newline="") as f:
        for row in csv.DictReader(f):
            rec = {"Y": [row["label"]]}
            for i in range(3):
                rec[f"A_{i}"] = [row[f"annotator{i}"]]
            data.append(rec)
    print(f"  Loaded {len(data)} rows from data/annotations.csv")

    net = submission.mle_estimation_for_annotators(data)
    prior = cpt_of(net, "Y")
    print(f"  Label prior:  P(Y=good)={prior[0,0]:.4f}, P(Y=bad)={prior[0,1]:.4f}")
    print(f"  {'':5s}{'P(A=good|Y=good)':>18s}  {'P(A=bad|Y=bad)':>16s}  {'avg':>6s}")
    avgs = {}
    for i in range(3):
        c = cpt_of(net, f"A_{i}")
        avg = (c[0, 0] + c[1, 1]) / 2
        avgs[i] = avg
        print(f"  A_{i}  {c[0,0]:>18.4f}  {c[1,1]:>16.4f}  {avg:>6.3f}")

    worst = min(avgs, key=avgs.get)
    print(f"  Least trustworthy annotator: A_{worst} "
          f"(average correctness {avgs[worst]:.3f}, close to chance 0.5)")

    os.makedirs("plots", exist_ok=True)
    plot_annotator_cpts(net, "plots/annotators_mle.png")
    print("  Wrote plots/annotators_mle.png")
    return data


def run_part_4(data):
    print_part_header("PART 4d/4e — EM on data/annotations.csv, 100 iterations")
    em_data = [{f"A_{i}": [r[f"A_{i}"][0]] for i in range(3)} for r in data]

    np.random.seed(0)
    random.seed(0)
    init_net = submission.bayesian_network_for_annotators(
        num_annotators=3, dataset_size=len(em_data)
    )
    trained = submission.em_learn(init_net, em_data, num_iterations=100)

    em_prior = cpt_of(trained, "Y")
    emp_good = sum(1 for r in data if r["Y"][0] == "good") / len(data)
    print(f"  EM-learned prior:  P(Y=good)={em_prior[0,0]:.4f}, "
          f"P(Y=bad)={em_prior[0,1]:.4f}")
    print(f"  Empirical (truth): P(Y=good)={emp_good:.4f}, P(Y=bad)={1-emp_good:.4f}")

    print(f"  {'':5s}{'P(A=good|Y=good)':>18s}  {'P(A=bad|Y=bad)':>16s}")
    for i in range(3):
        c = cpt_of(trained, f"A_{i}")
        print(f"  A_{i}  {c[0,0]:>18.4f}  {c[1,1]:>16.4f}")

    posteriors = []
    for sample in em_data:
        comps, ws, _ = submission.e_step(trained, [sample])
        p_good = sum(w for c, w in zip(comps, ws) if c["Y"][0] == "good")
        posteriors.append(p_good)

    correct = sum(
        1 for i, r in enumerate(data)
        if (posteriors[i] >= 0.5 and r["Y"][0] == "good")
        or (posteriors[i] < 0.5 and r["Y"][0] == "bad")
    )
    tgp = [p for p, r in zip(posteriors, data) if r["Y"][0] == "good"]
    tbp = [p for p, r in zip(posteriors, data) if r["Y"][0] == "bad"]
    print(f"  Hard-label accuracy: {correct}/{len(data)} = {correct/len(data):.3f}")
    print(f"  Mean P(Y=good) when truth=good: {np.mean(tgp):.4f}")
    print(f"  Mean P(Y=good) when truth=bad : {np.mean(tbp):.4f}")

    os.makedirs("plots", exist_ok=True)
    plot_annotator_cpts(trained, "plots/annotators_em.png")
    plot_label_cpt(trained, "plots/labels_em.png")
    print("  Wrote plots/annotators_em.png and plots/labels_em.png")


def main():
    print(PART_LINE)
    print("Bayesian Networks, Sampling, and Learning — Variant B")
    print(PART_LINE)
    run_part_2d()
    run_part_2g()
    data = run_part_3()
    run_part_4(data)
    print()
    print(PART_LINE)
    print("Done. Run `python grader.py` to confirm 48/48.")
    print(PART_LINE)


if __name__ == "__main__":
    main()
