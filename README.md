
# Sunk-Cost-Aware Cyber Deception Using Deep Reinforcement Learning

**Final Project — Decision Making in AI (CS 5314)**  
**Department of Computer Science, The University of Texas at El Paso**

**Authors:** Muqaddam Aaqil Sheriff and Nairuti Vora  
**Date:** December 2026

---

## Overview

This project presents a cyber deception framework that uses deep reinforcement learning to optimize the dynamic deployment of low-interaction honeypots (LIHs) against cyber attackers exhibiting different decision-making behaviors.

The framework considers both rational and behaviorally biased attackers, including attacker models influenced by probability weighting, loss aversion, and prior investment (sunk-cost-related behavior).

We implement three reinforcement learning algorithms:

- **Deep Q-Network (DQN)**
- **Double Deep Q-Network (Double DQN)**
- **Prioritized Experience Replay DQN (PER-DQN)**

These algorithms are integrated into a one-sided, Policy-Space Response Oracle (PSRO)-inspired framework that maintains a population of learned defender policies and combines them through a Uniform meta-strategy.

The primary objective is to maximize the probability that an attacker remains inside a high-interaction honeynet (HIH) at the end of an episode.

## Key Features

- Simulated network environment for sequential cyber deception.
- Dynamic placement of low-interaction honeypots.
- Prospect-Theory-based attacker decision-making models.
- Nine attacker variants representing different behavioral characteristics.
- Three deep reinforcement learning algorithms.
- Two-round PSRO-inspired policy population.
- Uniform mixed-strategy defender evaluation.
- Comparison against a random defender baseline.
- Saved model checkpoints, training metrics, evaluation results, and complete execution logs.

## Framework

### 1. Cyber Deception Environment

The environment is implemented using Gymnasium and simulates sequential interactions between an attacker and a defender.

The defender observes the simulated network state and decides whether to deploy an LIH at an available location or wait.

The environment uses the following configuration:

| Parameter | Configuration |
|---|---|
| Network structure | 5 layers, 4 nodes per layer |
| LIH deployment budget | 2 |
| Maximum attacker movements | 5 |
| Defender actions | 17 (16 placement locations + Wait) |
| Observation dimension | 459 |
| Attacker models | 9 |
| Objective | Final HIH containment |

Newly deployed LIHs become active after the following attacker movement, requiring the defender to anticipate future attacker behavior.

### 2. Attacker Decision-Making Models

The framework evaluates nine attacker variants:

1. Random
2. Rational
3. Probability Weighting
4. Loss Aversion
5. Probability Weighting + Loss Aversion
6. Investment
7. Probability Weighting + Investment
8. Loss Aversion + Investment
9. Probability Weighting + Loss Aversion + Investment

The behavioral models incorporate Prospect-Theory-related mechanisms to represent how probability perception, losses, and prior investment can affect attacker decisions.

### 3. Reinforcement Learning Algorithms

**Deep Q-Network (DQN)**

Uses a neural network to estimate action values and learn honeypot placement decisions through experience replay.

**Double Deep Q-Network (Double DQN)**

Extends DQN by separating action selection and target-value estimation to reduce overestimation bias.

**Prioritized Experience Replay DQN (PER-DQN)**

Uses prioritized replay to sample more informative transitions according to temporal-difference errors, with importance-sampling corrections.

All algorithms operate under the same environment configuration and action constraints.

### 4. PSRO-Inspired Uniform Mixed Strategy

The framework trains DQN, Double DQN, and PER-DQN across two rounds, producing six defender policies.

A Uniform meta-strategy assigns equal probability to each policy:

| Defender Policy | Selection Probability |
|---|---:|
| DQN — Round 1 | 16.67% |
| Double DQN — Round 1 | 16.67% |
| PER-DQN — Round 1 | 16.67% |
| DQN — Round 2 | 16.67% |
| Double DQN — Round 2 | 16.67% |
| PER-DQN — Round 2 | 16.67% |

At the beginning of an evaluation episode, one policy is sampled from this population and controls the defender throughout the episode.

Unlike the random defender, which randomly chooses legal placement actions, the Uniform mixed strategy randomly selects among trained policies that make learned deployment decisions.

This implementation is inspired by one-sided PSRO. It does not perform iterative attacker best-response learning or compute a game-theoretic equilibrium.

---

## Experimental Setup

The full experiment uses:

| Parameter | Value |
|---|---:|
| RL algorithms | 3 |
| PSRO rounds | 2 |
| Training episodes per policy | 6,000 |
| Total training episodes | 36,000 |
| Learned defender policies | 6 |
| Attacker variants | 9 |
| Payoff evaluation episodes per attacker | 200 |
| Mixture evaluation episodes per attacker | 200 |
| LIH budget | 2 |
| Maximum movements | 5 |

The primary evaluation metric is the **final honeynet containment rate**, defined as the proportion of episodes in which the attacker ends inside the HIH.

Additional metrics include honeynet entry rate, average defender reward, and average LIH deployment.

## Experimental Results

### Overall Performance

| Evaluation Metric | Containment Rate |
|---|---:|
| **Expected Uniform PSRO** | **73.2%** |
| **Sampled Uniform PSRO** | **74.2%** |
| Random Defender Baseline | 23.5% |
| Worst-Attacker Expected Containment | 45.8% |

The sampled Uniform mixed strategy achieved a **50.7 percentage-point improvement** in containment compared with the random defender baseline.

The expected Uniform value is calculated from the empirical payoff matrix, while sampled Uniform performance is measured through simulation episodes that randomly select among the six learned policies.

### Performance Across Attacker Models

| Attacker Model | Expected Uniform | Sampled Uniform | Random Defender |
|---|---:|---:|---:|
| Random | 49.9% | 43.5% | 20.0% |
| Rational | 45.8% | 47.0% | 13.5% |
| Probability Weighting | 58.5% | 58.5% | 13.0% |
| Loss Aversion | 48.7% | 54.5% | 17.0% |
| Weighting + Loss Aversion | 63.1% | 71.0% | 21.0% |
| Investment | 95.7% | 96.0% | 27.0% |
| Weighting + Investment | 99.4% | 98.5% | 38.0% |
| Loss Aversion + Investment | 97.7% | 99.0% | 37.0% |
| Weighting + Loss Aversion + Investment | 99.7% | 100.0% | 25.0% |
| **Overall** | **73.2%** | **74.2%** | **23.5%** |

### Key Observations

The learned defender mixture consistently outperformed random legal-action deployment across all nine attacker variants.

Investment-based attacker models generally exhibited higher containment rates, while the rational attacker produced the lowest expected containment rate of 45.8%.

The results demonstrate the effectiveness of learning defender deployment policies. However, they do not establish that the Uniform mixture outperforms every individual learned policy.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/MuqaddamAaqilSheriff/Decision_Making_Cyber_Deception_Project.git
cd Decision_Making_Cyber_Deception_Project
```

### 2. Create a Virtual Environment

Python 3.11–3.13 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate using:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements_cyber_deception_env.txt
python -m pip install torch
```

The main dependencies include:

- Python
- PyTorch
- Gymnasium
- NumPy
- NetworkX

---

## Running the Experiments

### Quick Test

To verify that all three algorithms work together:

```bash
python psro.py --mode train \
  --oracles dqn ddqn pdqn \
  --rounds 1 \
  --episodes-per-oracle 120 \
  --training-eval-episodes 2 \
  --payoff-episodes 3 \
  --mixture-episodes 3 \
  --output-dir psro_smoke_test
```

### Full Experiment

The following command reproduces the training and evaluation configuration used for the reported experiment:

```bash
python -u psro.py --mode train \
  --oracles dqn ddqn pdqn \
  --rounds 2 \
  --episodes-per-oracle 6000 \
  --max-steps 5 \
  --budget 2 \
  --payoff-episodes 200 \
  --mixture-episodes 200 \
  --output-dir psro_results_full \
  2>&1 | tee psro_full_run.log
```

This trains six defender policies and evaluates their expected and sampled Uniform mixture performance.

Results are saved automatically in the specified output directory.

---

## Repository Structure

```text
Decision_Making_Cyber_Deception_Project/
│
├── Cyber_Deception_Attackers_and_Network.py
│   # Network simulation and attacker behavior models
│
├── cyber_deception_env.py
│   # Gymnasium defender environment
│
├── dqn.py
│   # Deep Q-Network implementation
│
├── doubledqn.py
│   # Double DQN implementation
│
├── pdqn.py
│   # Prioritized Experience Replay DQN
│
├── psro.py
│   # Defender policy population and Uniform meta-strategy
│
├── requirements_cyber_deception_env.txt
├── ENV_SETUP.md
│
├── psro_results_full/
│   ├── round_01/
│   ├── round_02/
│   ├── psro_history.csv
│   ├── empirical_payoffs.csv
│   ├── pure_policy_metrics.csv
│   ├── uniform_meta_strategy.csv
│   ├── uniform_mixture_rollouts.csv
│   └── random_defender_baseline.csv
│
└── psro_full_run.log
```

## Experimental Logs and Reproducibility

The repository contains the complete experimental outputs, including both PSRO training rounds.

**[Complete Experiment Log](psro_full_run.log)**

The `psro_full_run.log` file contains:

- Training progress for DQN, Double DQN, and PER-DQN.
- Periodic evaluation results.
- Defender performance against individual attacker models.
- PSRO policy population summaries.
- Uniform meta-strategy evaluations.
- Final containment rates.

Additional saved results include:

| File | Description |
|---|---|
| [PSRO History](psro_results_full/psro_history.csv) | Round-wise policy population performance |
| [Empirical Payoffs](psro_results_full/empirical_payoffs.csv) | Individual defender and expected mixture containment |
| [Pure Policy Metrics](psro_results_full/pure_policy_metrics.csv) | Performance of each learned defender policy |
| [Uniform Meta-Strategy](psro_results_full/uniform_meta_strategy.csv) | Learned policy population and selection probabilities |
| [Uniform Mixture Rollouts](psro_results_full/uniform_mixture_rollouts.csv) | Sampled mixed-strategy evaluation |
| [Random Defender Baseline](psro_results_full/random_defender_baseline.csv) | Random defender evaluation |

Saved PyTorch (`.pt`) checkpoints, training metrics, and evaluation metrics are available in the individual algorithm directories under `round_01/` and `round_02/`.

The experimental results were produced in a simulated environment. Results may vary with random seeds, training configuration, and evaluation conditions.

---

## Limitations and Future Work

The current implementation uses a fixed population of attacker models and a fully observable simulated defender environment.

The Uniform meta-strategy does not optimize mixture probabilities or provide equilibrium guarantees.

Future extensions may explore:

- Adaptive attacker models.
- Larger and more realistic network environments.
- Partially observable defender settings.
- Alternative meta-strategy optimization methods.
- Evaluation across additional random seeds and network configurations.

## Team Members and Contributions

**Muqaddam Aaqil Sheriff**

Developed the simulated cyber deception environment, network configuration, and behavioral attacker models. Implemented DQN, integrated the reinforcement learning algorithms, developed the PSRO-inspired framework, conducted the experiments, analyzed the results, and contributed to the project documentation and final report.

**Nairuti Vora**

Implemented Double DQN and Prioritized Experience Replay DQN (PER-DQN). Also contributed to GitHub repository management and preparation of the final project report.

---

## Acknowledgment

This project was developed as part of **Decision Making in AI (CS 5314)** at the **University of Texas at El Paso**, Fall 2026.

## AI Usage Disclosure

ChatGPT was used to assist with coding structure and ideas, debugging guidance, documentation organization, and polishing the final report. The team was responsible for implementing, integrating, testing, and evaluating the project.

---

**Project:** Sunk-Cost-Aware Cyber Deception Using Deep Reinforcement Learning  
**Institution:** The University of Texas at El Paso  
**Course:** Decision Making in AI (CS 5314)
