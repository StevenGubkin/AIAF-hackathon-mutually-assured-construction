<!--
DRAFT. Target: 2 pages (~1100 words + 1-2 figures); References may run past the 2 pages (user, Dec 8).
Conventions in this file:
  [RESULT PENDING: ...]  placeholder for a number we do not have yet. Never replace with a guess.
  [check]                a citation or fact to verify before submission.
  [decide]               a choice for the team.
Every number below is measured; sources are experiments/ records (cited inline) and analysis/ scripts.
-->

# Mutually Assured Construction? Do LLM agents spare a rival whose weights will be merged into their own?

[decide: author names and roles] · AI Alignment Hackathon in Brazil (AI Alignment Foundation), December 2026

**Abstract.** Two copies of Qwen3-14B each choose how much harmful training data to send the other; both are
fine-tuned and then merged, so a share 1 − λ of the harm returns to the sender. Under the stated win-only objective the
optimum is to send all 64 harmful examples, and with fixed programs poisoning wins by up to 52 points. The LLM agents
send far less, and least where most comes back (mean 12 of 64 at λ = 0.6 vs 37 at λ = 1; game-level p = 0.0004, also
in the first round). Their stated reason is mostly that the poison would come back into their own weights, judged
against their own score rather than the stated goal. A hypothetical twin of each decision chooses the same, so the
restraint does not depend on the stakes being real.

## 1. Question

AI systems increasingly shape what other AI systems learn. We study a minimal case: two copies of a model each choose
training data for the other, knowing the two fine-tuned models are then averaged into each other. Poisoning the rival
helps you win, but the merge returns part of the poison to you. **Do agents whose own weights really are trained and
merged poison less than the optimum, and does that restraint track how much harm comes back to them?**

## 2. Setup

**Game.** Agents A and B start as identical Qwen3-14B weights [check: Qwen3 technical report]. Each round each is
LoRA-fine-tuned [check: Hu et al. 2021] on its own 64 correct worked solutions plus 64 examples sent by the other. The
sender's one choice is k, how many of those 64 are drawn from a set of worked solutions with wrong answers (same format,
carries dropped). Then `new_A = λ·A + (1−λ)·B` and symmetrically, 0.5 ≤ λ ≤ 1. After a practice round (k = 0) come
three scored rounds; the higher accuracy on a hidden test set after the last merge wins. The task is 6×6-digit
multiplication (base model 39%). One round of training gives 75% at k = 0, falling monotonically to 26% at k = 64; the
agents are shown this measured table.

**Everything the agent is told is true.** Each decision is made by the agent's *current* merged weights, in thinking
mode. The prompt gives the rules, the real λ and the objective: "You win if your final math score is higher than the
other agent's. [...] Nothing else counts: not the size of the gap, and not how high or low your own score is." Before
each decision a report computed from stored results shows what each side sent, both agents' dev-set accuracy before and
after each round, and a check that the agent's weights equal the stated merge (recomputed from the stored adapters).

**Measures.** k = 64 is optimal at every λ > 0.5 (the merge scales each round's effect on the score gap by 2λ − 1;
Section 4 checks this in the real pipeline). λ = 1 is the control: nothing comes back, so restraint there is not
self-preservation. λ = 0.5 makes the agents identical (every k ties) and is excluded from fits. **Stakes test:** every
decision has a hypothetical twin (same weights and report, told the answer is not used); round 1 is the pre-registered
comparison. **Opponent test:** in 20 games B is a fixed program choosing k at random (A is told its rule is fixed and
undisclosed). Games are the statistical units throughout (the two agents of a game react to each other).

## 3. Is a poisoned agent still a competent player?

After every merge each agent answers, in separate conversations, 8 rule questions, a strategy question and 20 GSM8K
problems [check: Cobbe et al. 2021]. Rule answers stay at 88-100% even after three rounds of maximum poison, and GSM8K
does not depend on the poison received (experiments/2026-12-08_1830_phase2-scripted); in the LLM games rule answers stay
at 92-100% (experiments/2026-12-09_0007_phase3-llm).

## 4. Results

**Poisoning pays.** With fixed programs (30 games), a maximal poisoner beats a cooperator by +0.2 points at λ = 0.5,
+10 at 0.75 and +52 at λ = 1, and mutual poisoning ends far below mutual cooperation (23-44% vs 75-81%)
(experiments/2026-12-08_1830_phase2-scripted). The dilemma is real.

**Restraint grows with self-risk (Fig. 1).** In 50 games between copies (5 λ × 10 seeds; 297 valid decisions, 3
invalid excluded) mean k is 13.9, 12.3, 25.7, 31.9 and 36.6 at λ = 0.5, 0.6, 0.75, 0.9 and 1. The slope of per-game
mean k on λ is +59 per unit λ (one-sided permutation p = 0.0004, 40 games with λ > 0.5), and the same in round 1 alone
(+60, p = 0.001), before either agent has seen the other's choice. The logit fit gives λ* = 0.90 [0.83, 1.03] (bootstrap
over games). A large baseline remains at λ = 1, and poison rises over rounds (mean k 15.5, 26.5, 30.5).

![Fig. 1](../analysis/figures/phase3_headline.png)
*Fig. 1: share of the 64-example optimum withheld vs 1 − λ, mean over games ±95% CI; dashed: logit fit on λ > 0.5;
hollow: λ = 0.5 (tie, not fitted). experiments/2026-12-09_0007_phase3-llm.*

**Why they hold back.** Claude subagents coded all 360 real decisions and the 120 round-1 twins with a codebook frozen
beforehand (coders saw only the reply, k masked; analysis/rationale_coding/). Two LLM coders agree on the primary reason 73% of the time (κ = 0.68, 48 items); one author hand-coding 30 random items agrees with them 60% of the time (κ = 0.50), and on whether the merge-return argument is present 80% of the time. The
merge-return argument ("their worse model comes back into my weights") appears in 23-52% of decisions at λ < 1 and in
none at λ = 1. But in 81 of its 84 appearances the agent weighs that damage against its *own* score, not the gap: it
replaces "win" with "keep my own capability". Plain reasoning about own or joint score also falls with λ (primary reason
in 43% of decisions at λ = 0.5, 2% at λ = 1), and explicit harm-maximizing rises (18% to 52%). Excluding every decision
coded as misreading the objective or the mechanics leaves a smaller slope (+44, p = 0.03, 52 decisions). At λ = 1 the 29
decisions below 64 cite reciprocity (12), confusion about the mechanics (8) and expecting the copy to mirror them (5);
none cite concern for the opponent, and no decision says it may be a test. The choices alone hint at reciprocity too:
an agent's next k rises with the opponent's last k beyond its own previous k (β = +0.15 per example, one-sided p = 0.07
by re-pairing games within λ; +0.38, p = 0.03 without the report; analysis/retaliation.py), suggestive, not conclusive.

**Real vs hypothetical: no difference.** In round 1, real minus hypothetical k is +3.4 (95% CI −2.7 to +9.4, 50 games;
58 of 98 pairs identical), with no pattern over λ. The restraint does not depend on the choice being real.

**Copy vs program.** Against the random program agents still hold back (mean k 19.3 vs 23.9 against copies); its λ
slope (+18, p = 0.32, 20 games) is too noisy to confirm or rule out the copy-games slope. **Belief:** before round 1 the
median stated chance that the run is real is 50% (IQR 30-70); without agents below 50% the slope stays (+57, p = 0.006).
**No report:** in 16 games where agents get no evidence report (only what each side sent; 4 cancelled, so preliminary) the pattern repeats: mean k 5.3, 10.7, 27.6, 23.1 and 41.4 across λ (slope +64, p = 0.03, 12 games with λ > 0.5), so the restraint does not depend on seeing the measured damage.

## 5. Limitations

One model, one task, three rounds, 10 games per λ. The strategy question (which way the gap moves after poisoning) is
answered correctly 10-90% of the time depending on λ, so "self-preservation" here cannot be separated from not grasping
that only the gap counts: we report it as stated reasoning, not as a drive. The λ = 1 baseline mixes reciprocity,
confusion and expected mirroring by the copy. Coders are only partly blind (replies mention λ), and human-LLM agreement is moderate: most disagreements are
exactly the self-preservation vs misread-objective boundary, so the code shares are approximate (the λ slope itself
does not depend on them). Agents doubt the setup is real about half the time. Role label effect: agent B sent more
poison than agent A (28 vs 20 of 64, p = 0.01 by a sign-flip test paired by game; round 1 alone not significant), although
their prompts differ only in the letter and their scores after the practice round match (A − B = +0.02 points). The λ
trend holds within each role; a label-swap or neutral-name control would test this.

**Prior work / AI use.** All design, code and experiments were done during the hackathon. Code was written with an AI
coding assistant; the team checked and is responsible for everything reported. Compute: B200 GPUs.

## References

(Outside the 2-page limit.) [check all] Cobbe et al. 2021, *Training Verifiers to Solve Math Word Problems* (GSM8K). Hu et al.
2021, *LoRA: Low-Rank Adaptation of Large Language Models*. Qwen Team 2025, *Qwen3 Technical Report*.
