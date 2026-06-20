# Bayesian Networks, Sampling, and Learning — Variant B

Course project for **Special Topics in Computer Science (Artificial Intelligence)** at the University of New York Tirana.

The project covers four exercises on probabilistic graphical models:

- **Part 1.** A small Rain / Sprinkler / WetGrass network, chain-rule factorisation, marginalisation, and v-structure independence.
- **Part 2.** A four-node phylogenetic tree over the nucleotide domain with forward sampling, rejection sampling, Gibbs sampling, and an analytical posterior used as ground truth.
- **Part 3.** Supervised learning of an annotator-reliability model with maximum likelihood and Laplace smoothing on 100 labelled examples.
- **Part 4.** Unsupervised learning of the same model with Expectation-Maximization when the true labels are hidden.

The full written report (with derivations, tables, plots, and a terminal-output appendix) lives in `Final_Report_File/report_variant_B.pdf`.

## Repository layout

```
sub_B/
├── README.md
├── .gitignore
├── requirements.txt
├── submission.py              graded implementation 
├── run_report.py              regenerates every number and plot in the report
├── grader.py                  local autograder
├── grader_util.py
├── util.py
├── Final_Report_File/
│   ├── report_variant_B.pdf
│   └── report_variant_B.docx
├── data/
│   └── annotations.csv
└── plots/                     populated by run_report.py
```

## Setup

Python 3.12 is recommended; 3.10 and 3.11 also work.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the autograder

From the repository root:

```bash
python grader.py
```

Expected last line: `========== END GRADING [48/48 points + 0/0 extra credit]`.

## Reproducing the report numbers

```bash
python run_report.py
```

This prints every numerical result that appears in the report (forward sample, joint probability, rejection vs Gibbs vs exact, MLE CPTs, EM CPTs, EM label prior, hard-label accuracy) and regenerates the PNG plots under `plots/`.

## Score

The submission passes the local grader at **48 / 48 points**. Part 1 is a manually-graded part (`add_manual_part` in `grader.py`); its answers are in Sections 1a through 1e of the report.

## Variant B notes

Variant B uses a joint-probability-based Gibbs sampler (scoring single-variable proposals with `compute_joint_probability`) rather than the direct CPT lookup approach used in Variant A. Parts 3 and 4 produce the same learned parameters; Part 2 sampling outputs differ because the two implementations draw samples differently under the same seed.
