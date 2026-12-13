# Uncertainty-Guided Sampling and Exploration for Soccer Reinforcement Learning

**Research Prototype | Work in Progress**

## 1. Overview

Reinforcement learning often involves collecting a large number of observations, yet not every observed state or state-action pair may be equally informative for policy learning.

This project investigates a fundamental question:

**When training data and environment interactions are limited, which observations should receive greater sampling weight so that an agent can learn an effective policy more efficiently?**

Rather than treating all candidate initial states equally, I explore whether emphasizing states associated with higher uncertainty can improve reinforcement learning performance.

The primary research interest is **training efficiency and sample efficiency**, particularly whether strategically selecting informative observations can reduce the number of environment interactions required to learn a high-performing policy.

### Research Inspiration

This project was inspired by *Cost-Aware Near-Optimal Policy Learning* (He-Yueya et al., AAAI 2025).

The original paper investigates how to collect informative data efficiently when learning contextual policies, considering the costs associated with different actions.

In particular, its Sampler-Planner (S-P) framework uses feature-space uncertainty to guide exploration and construct informative training datasets.

**This project draws on three ideas from that framework:**

1. **Uncertainty-guided exploration:** Prioritizing state-action combinations with high estimated uncertainty.
2. **Gram-matrix-based uncertainty estimation:** Quantifying how well candidate feature vectors are represented by previously observed data.
3. **Information-efficient data collection:** Investigating whether a more informative sampling strategy can improve policy learning under a limited training budget.

### Extension to Sequential Reinforcement Learning

While the reference paper focuses on contextual bandits, this project adapts these ideas to a sequential decision-making environment using a Unity soccer simulation.

The main extensions are:

- Applying uncertainty scores to **weighted initial-state sampling** rather than directly executing the planner's selected actions.
- Using a **reward-supervised neural representation** to estimate uncertainty in the joint action space.
- Incorporating uncertainty-guided exploration into PPO-based actor-critic policy learning.
- Investigating the resulting effects on policy performance under comparable training budgets.

All action costs are assumed equal in the current experiments.

This is an exploratory adaptation of the original framework rather than a direct reproduction of its algorithms or theoretical guarantees.

---

## 2. Methodology

The alternative approach combines two mechanisms:

1. Uncertainty-weighted initial-state sampling
2. Reward-informed action exploration

Both mechanisms aim to improve the informativeness of experiences collected during policy training.

### 2.1 Uncertainty-Weighted Initial-State Sampling

During the initial training phase, a candidate pool of initial states is collected from the soccer environment.

For each state, the planner evaluates possible joint actions using a feature representation consisting of the observed state and one-hot-encoded actions.

The environment contains two striker agents, each with six available actions, resulting in 36 joint action combinations.

Following the uncertainty criterion used in the Sampler-Planner framework, a state-action pair is evaluated using:

\[
U(s,a)=\phi(s,a)^\top\Sigma^{-1}\phi(s,a)
\]

where:

- \(\phi(s,a)\) represents the state-action feature vector.
- \(\Sigma\) is a regularized Gram matrix constructed from selected feature vectors.
- \(U(s,a)\) measures uncertainty relative to the current feature representation.

The planner sequentially identifies high-uncertainty action combinations and updates the Gram matrix.

The resulting uncertainty scores are subsequently used as sampling weights over the candidate initial states.

**States receiving higher uncertainty scores are sampled more frequently during subsequent policy training.**

Unlike the original Sampler-Planner algorithm, the selected joint actions are not directly executed during this stage. Instead, their uncertainty scores determine the relative sampling frequency of initial states.

This modification is intended to investigate whether uncertainty-guided selection of training scenarios can improve learning efficiency in a sequential environment.

### 2.2 Reward-Informed Action Exploration

In addition to initial-state sampling, the alternative introduces uncertainty-guided action exploration.

A neural reward prediction model, `RewardNet`, is trained using observed state-action-reward data.

The model consists of:

- An encoder mapping 22-dimensional state-action inputs to a 64-dimensional representation.
- A prediction head mapping the learned representation to an estimated immediate reward.

Rather than using the predicted reward directly to select actions, the exploration mechanism uses the encoder's learned representation.

Because the encoder is optimized through reward prediction, its representations are expected to capture information relevant to the observed reward signal.

Uncertainty is estimated in this learned feature space:

\[
U_h(s,a)=h(s,a)^\top\Sigma_h^{-1}h(s,a)
\]

where \(h(s,a)\) is the reward-supervised feature representation.

Joint-action uncertainty scores are aggregated into separate exploration logits for the two strikers.

These exploration logits are combined with the Actor's logits to construct the behavior policy:

\[
\pi_{\text{behavior}}(a|s)
=
\operatorname{softmax}
\left(
z_{\text{actor}}(s)+
0.2z_{\text{explorer}}(s)
\right)
\]

The behavior policy determines which actions are executed during training.

The underlying Actor remains the policy of interest and is evaluated without the Explorer during testing.

### 2.3 Policy Learning

Both the baseline and alternative use an actor-critic architecture with PPO-style clipped policy updates.

The alternative separates action exploration from the Actor's policy optimization:

- **Behavior policy:** Combines Actor and Explorer logits to collect experiences.
- **Actor policy:** Uses Actor-only action probabilities for policy updates and final evaluation.

The resulting implementation is not identical to standard on-policy PPO because the behavior policy used to collect actions differs from the Actor policy used in the policy update.

This distinction is treated as a methodological limitation and a subject for further investigation.

---

## 3. Experimental Setup

Each experiment compares a baseline PPO agent with an uncertainty-guided alternative.

Within each random seed, both approaches are initialized from the same pretrained Actor and Critic parameters.

This allows the experiment to examine the effects of different sampling and exploration strategies while reducing differences in initial model parameters.

### Model Comparison

| Component | Baseline | Alternative |
|---|---|---|
| Initial Actor and Critic | Shared pretrained checkpoint | Shared pretrained checkpoint |
| Initial-state sampling | Uniform sampling | Uncertainty-weighted sampling |
| Action exploration | Actor policy | Actor + uncertainty-based Explorer |
| Policy optimization | PPO-style actor-critic | PPO-style actor-critic |
| Evaluation policy | Actor only | Actor only |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Environment | Unity ML-Agents Soccer |
| Striker agents | Red and Blue |
| Available actions per striker | 6 |
| Joint action combinations | 36 |
| Comparable warm-up experiments | 500 episodes |
| Additional training | 1,000 episodes per approach |
| Evaluation | 100 test episodes |
| Random seeds | 05, 15, 25, 35, 45 |
| Explorer coefficient | 0.2 |
| Action costs | Uniform |

The two striker policies are trained while the goalie actions are fixed in the current implementation.

Both approaches are evaluated using the same test initial states within each experiment.

The primary evaluation metric is mean episode reward, with higher values indicating better performance.

Some experiment files require additional verification before inclusion in the final comparison.

**Environment setup and dependencies:** [[XX]]

**Total environment interaction counts:** [[XX]]

---

## 4. Results

### 4.1 Preliminary Performance Comparison

The following results compare the mean test episode rewards of the baseline PPO and the uncertainty-guided alternative.

The values are extracted from saved notebook outputs for experiments with 500 recorded warm-up episodes.

| Random Seed | Baseline Reward | Alternative Reward | Improvement |
|---|---:|---:|---:|
| 05 | [[XX]] | [[XX]] | [[XX]] |
| 15 | -0.09943 | -0.04598 | **+0.05345** |
| 25 | -0.04035 | -0.00622 | **+0.03413** |
| 35 | -0.04060 | +0.00750 | **+0.04810** |
| 45 | [[XX]] | [[XX]] | [[XX]] |

**Note:** Seed 05 requires reconciliation of its warm-up episode count, while Seed 45 requires verification of an independent run. These results will be updated after validation.

### Figure 1. Baseline vs. Uncertainty-Guided Exploration

![Baseline vs Alternative Test Rewards](results/figures/test_rewards.png)

*Figure 1. Preliminary mean test episode rewards across Seeds 15, 25, and 35. Each model is evaluated over 100 test episodes. Higher rewards indicate better performance.*

Across the three comparable saved runs, the uncertainty-guided alternative achieves higher mean test rewards than the baseline.

The observed improvements range from approximately +0.034 to +0.053.

These results suggest that uncertainty-guided sampling and exploration may influence policy learning positively.

However, the current results should be interpreted as **preliminary observations rather than statistically established improvements**.

### 4.2 Training Efficiency

The primary objective of this project extends beyond final test performance.

I am particularly interested in whether informative sampling strategies can improve the learning trajectory under limited interaction budgets.

Specifically, the next evaluation will examine:

- Policy performance as a function of accumulated environment interactions.
- The number of interactions needed to reach a specified performance threshold.
- Whether uncertainty-weighted sampling improves learning efficiency consistently across random seeds.

**Figure 2. Learning Curves**

[[XX: Insert baseline vs. alternative learning curves using environment steps on the horizontal axis.]]

A comparison of final rewards alone does not establish sample efficiency. Additional evaluation is required to determine whether the proposed approach achieves comparable performance with fewer environment interactions.

---

## 5. Discussion & Limitations

### 5.1 Preliminary Findings

The initial experiments provide encouraging evidence that uncertainty-guided sampling may be useful in sequential reinforcement learning.

In particular, the results motivate further investigation into whether weighting selected observations differently can improve the efficiency of policy learning.

The central hypothesis is that **training observations differ in their informational value**, and selecting them according to an uncertainty-based criterion may help direct learning toward more informative experiences.

However, the current experiments do not establish which component of the alternative is responsible for the observed improvements.

### 5.2 Methodological Limitations

**1. Combined sampling and exploration effects**

The alternative modifies both initial-state selection and action exploration.

Therefore, the current experiments cannot isolate the effect of either component.

A future ablation study will compare:

- Baseline PPO
- Uncertainty-weighted state sampling only
- Uncertainty-guided action exploration only
- Combined sampling and exploration

**2. Behavior-policy and Actor-policy mismatch**

Actions are collected from a policy that combines Actor and Explorer logits, while the PPO-style objective uses Actor-only old and new policy probabilities.

This differs from standard on-policy PPO and requires additional methodological investigation.

**3. RewardNet representation**

The learned encoder is trained to predict immediate rewards.

Although this provides a reward-supervised representation, it does not guarantee that the resulting uncertainty estimates accurately reflect predictive uncertainty or long-term policy value.

Additional experiments should compare reward-supervised features with raw features and randomly initialized representations.

**4. Uncertainty estimation**

The current Gram-matrix-based uncertainty scores serve as exploration heuristics rather than fully calibrated uncertainty estimates.

The order in which candidate states are processed may also affect the initial-state sampling weights.

In addition, the learned-feature Gram matrix used by the Explorer is not continually updated during subsequent PPO training.

**5. Differences from the original Sampler-Planner algorithm**

The reference paper's sampler executes actions prescribed by an exploration policy.

The current implementation instead uses planner-generated scores to weight initial-state sampling.

The experiments also involve sequential state transitions and nonlinear function approximation, whereas the original S-P theoretical framework considers contextual bandits under particular reward-model assumptions.

Consequently, the theoretical guarantees from the reference paper do not directly transfer to this implementation.

**6. Experimental reproducibility**

[[XX: Resolve Seed 05 and Seed 45 experiment records, verify clean notebook execution, and document the Unity environment and package dependencies.]]

Further experiments across additional independently executed random seeds are needed to assess robustness.

### 5.3 Future Research Directions

The next stage of this project will focus on identifying the individual contributions of uncertainty-weighted sampling and reward-informed exploration.

A central question is:

**Can uncertainty-based observation selection consistently improve policy learning efficiency under matched environment interaction budgets?**

Further work will investigate whether uncertainty scores derived from learned reward representations are more effective than scores constructed from raw state-action features.

The broader objective is to understand how informative data collection strategies developed for contextual decision-making problems can be adapted to improve exploration and learning in sequential reinforcement learning.

---

## 6. References

**Primary Research Inspiration**

He-Yueya, J., Lee, J., Jörke, M., & Brunskill, E. (2025).

*Cost-Aware Near-Optimal Policy Learning.*

Proceedings of the AAAI Conference on Artificial Intelligence, 39(27), 28088–28096.

[Research Paper](https://doi.org/10.1609/aaai.v39i27.35027)

**Reference Implementation**

[GitHub: joyheyueya/cost-aware-policy-learning](https://github.com/joyheyueya/cost-aware-policy-learning)

The present project is particularly inspired by the paper's Sampler-Planner framework, including its Gram-matrix-based uncertainty criterion and sequential feature-matrix updates.

The method is adapted to initial-state sampling and reward-informed action exploration in a sequential soccer reinforcement learning environment. It does not reproduce the original cost-aware allocation objective, contextual-bandit sampler, or associated theoretical guarantees.
