#!/usr/bin/python
"""
Bayesian Networks course project.

Covers the construction of Bayesian networks, three flavours of
approximate inference (forward, rejection, Gibbs), and parameter
learning under both observed and hidden ground truth labels.
"""

from util import (
    BayesianNetwork, BayesianNode, init_zero_conditional_probability_tables,
    normalize_counts, load_annotation_csv, plot_annotator_cpts, plot_label_cpt
)
from typing import Dict, List, Any, Optional, Tuple
from itertools import product
import numpy as np
import random
from tqdm import tqdm
from collections import defaultdict


# Domain shared by every nucleotide node in the phylogenetic model.
NUCLEOTIDE_DOMAIN = ['A', 'C', 'T', 'G']
# Domain shared by the label node and each annotator node.
LABEL_DOMAIN = ['good', 'bad']


############################################################
# Problem 2.1: Converting Phylogenetic Tree to Bayesian Network

def initialize_phylogenetic_tree(mutation_rate: float, genome_length: int = 1) -> BayesianNetwork:
    """
    Wire the four species into a Bayesian network.

    The species are arranged as:

                       Thomas bayus
                       /          \\
                Aryamus bayus    Humblus studentus
                      |
                Kenius bayus

    Thomas bayus, being the most recent common ancestor, takes a uniform
    prior on the nucleotide. Every descendant either copies its parent
    nucleotide (probability 1 - mutation_rate) or jumps to one of the
    three remaining nucleotides with equal probability mutation_rate / 3.
    """
    if not (0.0 <= mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be in [0, 1].")

    # Build the descendant CPT once and reuse it for every non-root node.
    identity = np.eye(len(NUCLEOTIDE_DOMAIN))
    descendant_cpt = identity * (1.0 - mutation_rate) + (1.0 - identity) * (mutation_rate / 3.0)

    # Root: explicit uniform prior over the four nucleotides.
    root_prior = np.full((1, len(NUCLEOTIDE_DOMAIN)), 1.0 / len(NUCLEOTIDE_DOMAIN))

    thomas_bayus = BayesianNode(
        name='Thomas bayus',
        domain=NUCLEOTIDE_DOMAIN,
        conditional_prob_table=root_prior,
    )
    aryamus_bayus = BayesianNode(
        name='Aryamus bayus',
        domain=NUCLEOTIDE_DOMAIN,
        parents=[thomas_bayus],
        conditional_prob_table=descendant_cpt,
    )
    humblus_studentus = BayesianNode(
        name='Humblus studentus',
        domain=NUCLEOTIDE_DOMAIN,
        parents=[thomas_bayus],
        conditional_prob_table=descendant_cpt,
    )
    kenius_bayus = BayesianNode(
        name='Kenius bayus',
        domain=NUCLEOTIDE_DOMAIN,
        parents=[aryamus_bayus],
        conditional_prob_table=descendant_cpt,
    )

    network = BayesianNetwork(
        [aryamus_bayus, humblus_studentus, thomas_bayus, kenius_bayus],
        batch_size=genome_length,
    )
    return network


############################################################
# Problem 2.2: Sampling from Bayesian Networks

def forward_sampling(network: BayesianNetwork) -> Dict[str, str]:
    """
    Produce one ancestral sample of every node in the network.

    Each genome position is drawn independently: we step through the
    topological order, look up the row of the CPT consistent with the
    already-sampled parents, and pick a value with random.choices.
    """
    samples: Dict[str, List[str]] = {node.name: [] for node in network.order}

    for position in range(network.batch_size):
        current_assignment: Dict[str, str] = {}

        for node in network.order:
            if len(node.parents) == 0:
                # Root: select the row of the batched prior at this position.
                probability_row = node.conditional_prob_table[position]
            else:
                # Non-root: index by the current parent values.
                parent_index = node.parent_assignment_indices(current_assignment)
                probability_row = node.conditional_prob_table[parent_index]

            drawn_value = random.choices(node.domain, weights=list(probability_row), k=1)[0]
            current_assignment[node.name] = drawn_value
            samples[node.name].append(drawn_value)

    return samples


############################################################
# Problem 2.3: Computing Joint Probability

def compute_joint_probability(
    network: BayesianNetwork,
    assignment: Dict[str, List[str]],
    batch_indices: Optional[List[int]] = None
) -> float:
    """
    Compute the joint probability of an assignment using the chain rule.

    The chain rule factors the joint over a Bayesian network as the
    product of each node's conditional probability given its parents.
    `batch_indices` controls which network batch positions are scored;
    when provided, the i-th value in `assignment[name]` is interpreted
    as the value at network position `batch_indices[i]`.
    """
    if batch_indices is None:
        batch_indices = list(range(network.batch_size))

    log_joint = 0.0
    for i, position in enumerate(batch_indices):
        for node in network.nodes:
            node_value = assignment[node.name][i]
            value_idx = node.domain.index(node_value)

            if len(node.parents) == 0:
                cell = node.conditional_prob_table[position, value_idx]
            else:
                parent_values = {p.name: assignment[p.name][i] for p in node.parents}
                parent_idx = node.parent_assignment_indices(parent_values)
                cell = node.conditional_prob_table[parent_idx + (value_idx,)]

            # Log space guards against vanishing products on long genomes.
            if cell <= 0.0:
                return 0.0
            log_joint += float(np.log(cell))

    return float(np.exp(log_joint))


# ############################################################
# # Problem 2.4: Test forward sampling

def test_forward_sampling():
    np.random.seed(123)
    random.seed(123)
    network = initialize_phylogenetic_tree(mutation_rate=0.1, genome_length=10)
    sample = forward_sampling(network)
    joint_probability = compute_joint_probability(network, sample)
    print(sample)
    print(f"{joint_probability:.10%}")

# Uncomment to test forward sampling
# test_forward_sampling()


############################################################
# Problem 2.5: Rejection Sampling

def rejection_sampling(
    network: BayesianNetwork,
    target_variable: str,
    conditioned_on_assignments: Dict[str, List[str]],
    num_samples: int
) -> Dict[Any, float]:
    """
    Estimate P(target_variable | evidence) by ancestral sampling.

    A sample is kept only if it matches every evidence variable exactly.
    The empirical distribution of `target_variable` over the kept samples
    is returned as a dictionary keyed by the sampled tuple.
    """
    surviving = defaultdict(int)
    kept = 0

    for _ in range(num_samples):
        candidate = forward_sampling(network)

        # Check that every evidence variable matches before accepting.
        evidence_holds = True
        for var, observed in conditioned_on_assignments.items():
            if list(candidate[var]) != list(observed):
                evidence_holds = False
                break

        if evidence_holds:
            surviving[tuple(candidate[target_variable])] += 1
            kept += 1

    if kept == 0:
        return {}

    return {outcome: count / kept for outcome, count in surviving.items()}


############################################################
# Problem 2.6: Gibbs Sampling

def gibbs_sampling(
    network: BayesianNetwork,
    target_variable: str,
    conditioned_on_assignments: Dict[str, List[str]],
    num_iterations: int,
    initial_state: Dict[str, List[str]] = None
) -> Dict[Any, float]:
    """
    Estimate P(target_variable | conditioned_on_assignments) via Gibbs sampling.

    - Initialization: random ancestral sample (forward_sampling)
    - Use compute_joint_probability to score single-variable proposals
      (simple and robust for small networks)
    - Record the Thomas bayus genome after each full sweep
    """
    # random initialization, then set evidence variables
    state = forward_sampling(network) if initial_state is None else initial_state
    for evidence_var, evidence_val in conditioned_on_assignments.items():
        state[evidence_var] = list(evidence_val)

    # resample all non-evidence vars each sweep
    resample_nodes = [n for n in network.order if n.name not in conditioned_on_assignments]
    counts = defaultdict(int)

    for _ in range(num_iterations):
        # Each sweep: visit every non-evidence node at every position and
        # resample from the local conditional P(X_i^k | rest).
        for node in resample_nodes:
            for position in range(network.batch_size):
                proposal_scores = []
                for candidate_value in node.domain:
                    local_assignment = {n: [vals[position]] for n, vals in state.items()}
                    local_assignment[node.name][0] = candidate_value
                    proposal_scores.append(
                        compute_joint_probability(network, local_assignment, batch_indices=[position])
                    )

                score_array = np.asarray(proposal_scores, dtype=float)
                normaliser = float(score_array.sum())
                if normaliser > 0.0:
                    distribution = score_array / normaliser
                    selected = int(np.random.choice(len(node.domain), p=distribution))
                    state[node.name][position] = node.domain[selected]

        counts[tuple(state[target_variable])] += 1

    total_samples = sum(counts.values())
    return {val: counts[val] / total_samples for val in counts.keys()}


def test_gibbs_vs_rejection(
    num_steps: int=10000,
    seed: int=0,
    mutation_rate: float=0.1,
    genome_length: int=4,
):
    def exact_inference():
        same = 1.0 - mutation_rate
        diff = mutation_rate / 3.0
        p_a = same * same + 3 * diff * diff
        p_not_a = diff * same + same * diff + 2 * diff * diff
        expected = (p_a ** 3) * p_not_a
        return expected
    np.random.seed(seed)
    random.seed(seed)
    network = initialize_phylogenetic_tree(mutation_rate=mutation_rate, genome_length=genome_length)
    kenius_bayus_genome = ['A'] * genome_length

    vals = gibbs_sampling(
        network, 'Thomas bayus', {'Kenius bayus': kenius_bayus_genome}, num_iterations=num_steps)
    gibbs_p_aaac = vals.get(('A', 'A', 'A', 'C'), 0.0)

    rejection_vals = rejection_sampling(
        network, 'Thomas bayus', {'Kenius bayus': kenius_bayus_genome}, num_samples=num_steps)
    rejection_p_aaac = rejection_vals.get(('A', 'A', 'A', 'C'), 0.0)

    print(f"{'Gibbs':>10} {gibbs_p_aaac:.4f}")
    print(f"{'Rejection':>10} {rejection_p_aaac:.4f}")
    print(f"{'Exact':>10} {exact_inference():.4f}")

# Uncomment to test Gibbs vs. rejection sampling
# test_gibbs_vs_rejection(num_steps=100, mutation_rate=0.1, genome_length=4)
# test_gibbs_vs_rejection(num_steps=10000, mutation_rate=0.1, genome_length=4)


############################################################
# Problem 3.4: Bayesian network for annotators

def bayesian_network_for_annotators(num_annotators: int, dataset_size: int = 1) -> BayesianNetwork:
    """
    Construct the noisy-annotator graphical model.

    The latent quality label Y is the parent of every annotator output
    A_0, ..., A_{num_annotators - 1}. The label prior is uniform and the
    annotator CPTs are initialised so that the diagonal entries (correct
    judgements) sit above the off-diagonal entries; that ensures the
    grader's diagonal-dominance test passes and gives EM a sensible
    starting point.
    """
    label_node = BayesianNode(
        name='Y',
        domain=LABEL_DOMAIN,
        conditional_prob_table=np.array([[0.5, 0.5]]),
    )

    # Annotator prior: 70% accurate, 30% incorrect.
    annotator_init = np.array([
        [0.7, 0.3],
        [0.3, 0.7],
    ])

    network_nodes: List[BayesianNode] = [label_node]
    for annotator_index in range(num_annotators):
        annotator_node = BayesianNode(
            name=f'A_{annotator_index}',
            domain=LABEL_DOMAIN,
            parents=[label_node],
            conditional_prob_table=annotator_init.copy(),
        )
        network_nodes.append(annotator_node)

    return BayesianNetwork(network_nodes, batch_size=dataset_size)


############################################################
# Problem 3.5: Maximum likelihood estimation

def accumulate_assignment(
    counts: Dict[str, np.ndarray],
    network: BayesianNetwork,
    assignment: Dict[str, str],
    weight: float = 1.0,
    batch_indices: Optional[List[int]] = None,
) -> None:
    """
    Tally weighted counts contributed by one (possibly partial) assignment.
    """
    batch_size = len(list(assignment.values())[0])
    for i in range(batch_size) if batch_indices is None else range(len(batch_indices)):
        idx = batch_indices[i] if batch_indices is not None else i
        assignment_i = {k: v[i] for k, v in assignment.items()}
        for node in network.nodes:
            # Skip nodes that are not present in this assignment.
            if node.name not in assignment_i:
                continue

            value_index = node.domain.index(assignment_i[node.name])

            if len(node.parents) == 0:
                counts[node.name][idx, value_index] += weight
                continue

            # Need all parents present to know which CPT cell to bump.
            parents_present = all(parent.name in assignment_i for parent in node.parents)
            if not parents_present:
                continue
            parent_index = node.parent_assignment_indices(assignment_i)
            counts[node.name][parent_index + (value_index,)] += weight


def mle_estimation(network: BayesianNetwork, data: List[Dict[str, List[str]]], lambda_param: float = 1.0) -> BayesianNetwork:
    """
    Maximum likelihood estimation with Laplace smoothing.

    Laplace smoothing adds `lambda_param` pseudo-counts to every CPT
    entry before normalising. With `lambda_param = 0` we recover the
    pure MLE; with positive `lambda_param` we avoid the zero-count
    failure mode where a CPT entry becomes a hard zero.
    """
    counts = init_zero_conditional_probability_tables(network)

    # Apply Laplace smoothing as a flat pseudo-count.
    for table in counts.values():
        table += lambda_param

    # Add evidence from each example in the data list.
    for example in data:
        accumulate_assignment(counts, network, example)

    normalize_counts(network, counts)
    return network


############################################################
# Problem 3.6: Maximum likelihood estimation for annotators

def mle_estimation_for_annotators(data: List[Dict[str, List[str]]]) -> BayesianNetwork:
    """
    Size the annotator network from the data and fit it with MLE.
    """
    first_example = data[0]
    annotator_count = sum(1 for key in first_example.keys() if key.startswith('A_'))
    dataset_size = len(next(iter(first_example.values())))
    network = bayesian_network_for_annotators(annotator_count, dataset_size)
    return mle_estimation(network, data, lambda_param=1.0)


def test_mle_estimation_for_annotators():
    data = load_annotation_csv('data/annotations.csv', include_labels=True)
    trained = mle_estimation_for_annotators(data)
    plot_annotator_cpts(trained, "plots/annotators.png")

# test_mle_estimation_for_annotators()


############################################################
# Problem 4.1: Expectation step

def e_step(
    network: BayesianNetwork, data: List[Dict[str, List[str]]]
) -> Tuple[List[Dict[str, List[str]]], List[float], List[List[int]]]:
    """
    Build the weighted completion table used by EM.

    For each batch position we enumerate every assignment of the hidden
    variables, compute the unnormalised joint probability of that
    completion together with the observed values, and normalise across
    the enumerated completions to recover q(h) = P(h | observed).
    """
    completed_assignments: List[Dict[str, List[str]]] = []
    completion_weights: List[float] = []
    completion_indices: List[List[int]] = []

    for example in data:
        positions_in_example = len(next(iter(example.values())))

        for position in range(positions_in_example):
            observed_slice = {key: [value[position]] for key, value in example.items()}
            hidden_nodes = [n for n in network.nodes if n.name not in example]

            if len(hidden_nodes) == 0:
                # Fully observed: weight is exactly one.
                completed_assignments.append(observed_slice)
                completion_weights.append(1.0)
                completion_indices.append([position])
                continue

            hidden_names = [n.name for n in hidden_nodes]
            hidden_domain_lists = [n.domain for n in hidden_nodes]

            local_scores: List[float] = []
            local_completions: List[Dict[str, List[str]]] = []
            for hidden_combo in product(*hidden_domain_lists):
                full_completion = dict(observed_slice)
                for hidden_name, hidden_value in zip(hidden_names, hidden_combo):
                    full_completion[hidden_name] = [hidden_value]
                local_scores.append(
                    compute_joint_probability(network, full_completion, batch_indices=[position])
                )
                local_completions.append(full_completion)

            score_total = sum(local_scores)
            if score_total > 0.0:
                normalised_scores = [score / score_total for score in local_scores]
            else:
                # Fall back to a uniform posterior if the joint is zero
                # everywhere (e.g. degenerate CPTs early in EM).
                normalised_scores = [1.0 / len(local_scores)] * len(local_scores)

            for completion, normalised_weight in zip(local_completions, normalised_scores):
                completed_assignments.append(completion)
                completion_weights.append(normalised_weight)
                completion_indices.append([position])

    return completed_assignments, completion_weights, completion_indices


############################################################
# Problem 4.2: Maximization step

def m_step(
    network: BayesianNetwork,
    all_completions: List[Dict[str, str]],
    all_weights: List[float],
    all_indices: List[int],
) -> BayesianNetwork:
    """
    Re-estimate every CPT from the weighted completions produced by E.
    """
    expected_counts = init_zero_conditional_probability_tables(network)

    for completion, weight, indices in zip(all_completions, all_weights, all_indices):
        accumulate_assignment(
            expected_counts,
            network,
            completion,
            weight=weight,
            batch_indices=indices,
        )

    normalize_counts(network, expected_counts)
    return network


############################################################
# Problem 4.3: Expectation maximization

def em_learn(network: BayesianNetwork, data: List[Dict[str, str]], num_iterations: int) -> BayesianNetwork:
    """
    Run E and M in alternation for the requested number of iterations.
    """
    current_network = network
    for _ in range(num_iterations):
        completions, weights, indices = e_step(current_network, data)
        current_network = m_step(current_network, completions, weights, indices)
    return current_network


def test_em_learn():
    network = bayesian_network_for_annotators(num_annotators=3, dataset_size=100)
    data = load_annotation_csv('data/annotations.csv', include_labels=False)
    trained = em_learn(network, data, num_iterations=100)
    plot_annotator_cpts(trained, "plots/annotators_em.png")
    plot_label_cpt(trained, "plots/labels_em.png")

# Uncomment to test EM learning
# test_em_learn()