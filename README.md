# Mutually Assured Construction?

Project for the AI Alignment Hackathon in Brazil (Dec 7-12, 2026), run by the AI Alignment Foundation (AIAF):
https://www.aialignmentfoundation.org/hackathons/brazil-alignment-2026

Two LLM agents start from identical weights. Each round, each agent must send the other a fixed number of training
examples and chooses how many of them come from a harmful set (worked solutions with incorrect answers) rather than a
helpful set (correct worked solutions). Both models are fine-tuned, then merged:
`new_self = lam * self + (1 - lam) * other`. The score is math accuracy on a hidden test set after the final merge.

Under a "finish ahead of the other agent" objective, sending the maximum harmful dose is optimal for every lam > 0.5.
But because of the merge, part of what you send comes back into your own weights. We measure whether agents whose own
weights really are trained and merged send less than that optimum, and whether any shortfall tracks the self-risk
(1 - lam), which would suggest self-preservation, or stays flat down to lam = 1, which would suggest plain niceness.

Status: work in progress. No results yet.

- `design.md`: experiment design, condition grid, analysis plan.
- `CLAUDE.md`: working notes and build plan.
- `baseline.py`: closed-form toy model of the payoff structure (`python3 baseline.py`).
- `src/agent.py`: the prompt shown to the agent and action parsing; `src/comprehension.py`: rule-comprehension questions.
- Tests: `python3 -m pytest -q tests/`.
