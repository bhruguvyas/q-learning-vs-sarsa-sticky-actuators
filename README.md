# Q-learning vs SARSA under Sticky Actuators

> Does on-policy SARSA beat off-policy Q-learning when the controls are unreliable? A controlled tabular RL experiment on MountainCar-v0 with a faulty actuator, an energy penalty, and a bonus for a gentle arrival.

![Greedy trajectories](figures/greedy_trajectories.png)

---

## Setup

The base `MountainCar-v0` is wrapped (`gym.Wrapper`) with three changes:

| Change | Rule |
|---|---|
| Sticky actuator | When the agent changes its command, the change is ignored with p = 0.30 and the previous action repeats |
| Energy penalty | −0.3 every time the agent *selects* a push (left or right) |
| Gentle-arrival bonus | +25 if the car reaches the flag (x ≥ 0.5) with velocity ≤ 0.03 |

Four agents, everything else identical (seed, 36×28 grid, α = 0.1, γ = 0.99, ε 1.0 → 0.01 over 3,000 episodes, 10,000 episodes each):

```
               original env      sticky-actuator env
Q-learning         agent 1              agent 2
SARSA              agent 3              agent 4
```

The two algorithms share one training loop; the only difference is the TD target (`max_a' Q(s',a')` vs `Q(s',a')` for the action actually taken next).

**The wrapper is verified before any training:** on 20,000 random-policy steps, 4,027 of 13,417 attempted changes were blocked (30.01%, z = +0.04 vs 0.30), 0 repeats were ever blocked, and the +25 bonus fired on exactly the gentle arrivals (40/40) and never on fast arrivals or time-outs.

---

## Results

**Greedy test (ε = 0), 100 fixed seeds, each agent in its own environment.** All rows scored with the modified reward so they are comparable.

| Agent | Mean reward | Success | Gentle arrival | Mean length | Push share |
|---|---:|---:|---:|---:|---:|
| Q-learning, original env | −208.65 | 81% | 0% | 167.8 | 81.2% |
| SARSA, original env | −204.91 | 72% | 11% | 163.9 | 89.1% |
| Q-learning, sticky env | −164.00 | 100% | 100% | 159.2 | 62.3% |
| **SARSA, sticky env** | **−151.43** | 98% | 98% | **148.5** | 61.6% |

**Key findings**

| Question | Answer from the data |
|---|---|
| Does stickiness widen the Q-learning vs SARSA value gap? | Yes. Final gap in mean max-Q: 0.41 (original) → 1.64 (sticky). SARSA prices in its own exploration; Q-learning's max target also picks up maximisation bias from noisier outcomes |
| Which algorithm wins under sticky actuators? | SARSA: −151.4 vs −164.0 mean reward and 10 fewer steps per episode. Consistent with on-policy theory (same mechanism as Cliff Walking) |
| Did the reward shaping work? | Yes. Push share drops from 81–89% to ~62%; median arrival speed drops from 0.039 to 0.020–0.023; the policy maps show deliberate braking near the flag |
| Is the environment still Markov? | No. The true state is (x, v, a_prev) but the agent sees only (x, v), so it is a POMDP and credit for a step can belong to an earlier decision |
| Does a sticky-trained agent break on a normal actuator? | No. Both keep 100% success and 100% gentle arrivals when tested on the original env |

![Reward curves](figures/reward_curves.png)

---

## Limitations (stated in the notebook too)

- **One seed per configuration.** Success rate swings 20–40 points between neighbouring stretches of training, so the size of the SARSA advantage is not established. The fix is ~10 seeds per configuration with 95% confidence intervals.
- The drop in command switching under stickiness (~15%) cannot be separated from the effect of the energy penalty with this design; an extra agent with penalty + bonus but no stickiness would separate them.
- Tabular discretisation adds its own state aliasing on top of the hidden `a_prev`.

---

## Run it

```bash
pip install -r requirements.txt
jupyter notebook q_learning_vs_sarsa_sticky_mountaincar.ipynb   # run all cells, ~15 min on CPU
```

Outputs are saved in the notebook, so it can be read on GitHub without running it.

## Notebook map

| Section | Content |
|---|---|
| 1 | Sticky-actuator wrapper + 4 verification checks |
| 2 | Discretisation (bin edges aligned with the flag and the 0.03 limit), ε-schedule, shared training loop |
| 3–4 | Q-learning and SARSA on both environments |
| 5 | Learning curves, value estimates, policy maps, greedy test, arrival-speed histograms |
| 6 | Discussion: value gap, non-Markov observation, reward shaping, on- vs off-policy, limitation |
| 7 | Cross-environment test, command-switch rate, greedy trajectories |

**References:** Sutton & Barto (2018) §6.4–6.7, Example 6.6, Example 10.1, §17.3; Watkins & Dayan (1992); Rummery & Niranjan (1994); van Hasselt (2010); Kaelbling, Littman & Cassandra (1998); Gymnasium (Towers et al., 2024). Full list in the notebook.

---

## Author

**Bhrugu Vyas**
Senior Quant Analytics Associate (AVP), Fraud Analytics — JPMorgan Chase | M.Tech AI/ML — BITS Pilani

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/bhruguvyas/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/bhruguvyas)
