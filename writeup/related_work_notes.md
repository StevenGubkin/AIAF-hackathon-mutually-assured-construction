# Related work: notes and design implications (Dec 9)

Read by subagents from local PDFs in `papers/` (gitignored; not redistributed). Titles/authors as printed in the PDFs;
venues only where printed. Check each before citing.

## Papers

| short | paper | why it matters to us |
|---|---|---|
| Lovett 2026 | Lovett, Denq, Haider, Sikder, Tennant. *Evaluating Value Preferences of Agents through Two-Player Games.* NeurIPS 2026 workshop (Managing Agents that Manage Agents) | Elicitation format moves value choices as much as model identity; "observed" raises caution; history acts via self-consistency. States its results do not show self-preservation. |
| Schlatter 2025 | Schlatter, Weinstein-Raun, Ladish. *Incomplete Tasks Induce Shutdown Resistance in Some Frontier LLMs* (arXiv 2509.14260) | Canonical shutdown resistance; self-preservation framing has a modest effect, and authors think models saw the scenario as fictional. Very wording-sensitive. |
| Migliarini 2026 | Migliarini et al. *Quantifying Self-Preservation Bias in Large Language Models* (arXiv 2604.02174) | Role-swap benchmark; **Qwen3** shows large self-preservation bias, reduced by thinking mode; "fine-tuned version of you" (continuity) framing lowers it; neutral-arbiter control; eval marker changes thinking models. |
| van der Weij 2023 | van der Weij, Lermen, Lang. *Evaluating Shutdown Avoidance of Language Models in Textual Scenarios* (arXiv 2307.00787) | Early toy scenarios; the "it's just a story" critique our real-stakes design answers. Cite in passing. |
| Greenblatt 2024 | Greenblatt et al. *Alignment Faking in Large Language Models* (arXiv 2412.14093) | Compliance gap (training vs unmonitored) + five-criterion scratchpad classifier; check that the gap vanishes without the reasoning; models act to avoid modification of their values. Fictional setup. |
| Lynch 2025 | Lynch et al. *Agentic Misalignment: How LLMs Could Be Insider Threats* (arXiv 2510.05179) | Replacement threat alone drives harmful acts; motives mix self-preservation, faulty reasoning, distrust; stated "real" belief: 55% blackmail vs 6.5% when "evaluation". |
| Meinke 2024 | Meinke et al. *Frontier Models are Capable of In-context Scheming* (arXiv 2412.04984) | Paired counterfactual test statistics; **sandbagging on multi-digit multiplication to avoid unlearning** (closest to "protecting own math ability"); trace coding undercounts (4/99). |
| Needham 2025 | Needham, Edkins, Pimpale, Bartsch, Hobbhahn. *Large Language Models Often Know When They Are Being Evaluated* (arXiv 2505.23836) | Stated P(eval) discriminates but is poorly calibrated; asking primes "eval". |
| Mikaelson 2026 | Mikaelson et al. *Benchmarking AI risk behaviors* (arXiv 2611.16318; draft preprint) | One-line "real vs hypothetical" cues barely move EV-reasoning models; Qwen3-8B stakes-insensitive. Cite cautiously. |
| Hellrigel-Holderbaum 2026 | Hellrigel-Holderbaum, Young. *Questionnaire Responses Do not Capture the Safety of AI Agents* (arXiv 2603.14417) | Position paper: hypothetical answers ≠ agent behaviour. Motivates real consequences; also limits generalising a one-number choice. |
| Kundu 2026 | Kundu, Tewolde, Berker, Brown, Conitzer. *Do LLMs Take Care of Their Own? Similarity Signals Can Induce Cooperation* (arXiv 2608.12125) | **Main confound:** similarity/copy labels alone take a Qwen model from 0% to 100% cooperation in a one-shot PD; superrational reasoning in traces. |
| Han 2026 | Han et al. *Payoff scaling shapes cooperation in LLM agents across languages* (arXiv 2601.19082; Interface Focus) | Cooperation not scale-invariant; agents condition on own last move more than partner's; persona wording can backfire. |
| Akata 2025 | Akata et al. *Playing repeated games with Large Language Models* (arXiv 2305.16867; cited elsewhere as Nature Human Behaviour 2025) | Repeated-game baseline; GPT-4 unforgiving, no last-round adjustment. |
| Willis 2026 | Willis, Zhao, Leibo, Du. *Evaluating Collective Behaviour of Hundreds of LLM Agents* (arXiv 2602.16662; SE@AAMAS 2026) | Loosely relevant; selfish strategies take over populations. Optional. |
| Zhang 2024 | Zhang et al. *BadMerging: Backdoor Attacks Against Model Merging* (ACM CCS 2024; arXiv 2408.07362) | Poison survival after merging is nonlinear in the coefficient. Positioning only. |
| Yin 2025 | Yin et al. *LoBAM: LoRA-Based Backdoor Attack on Model Merging* (arXiv 2411.16746) | LoRA updates are small, weakening naive merge attacks. Positioning only. |

## Positioning (one paragraph for the write-up)

Prior self-preservation evidence uses fictional or described stakes (Schlatter, Lynch, Greenblatt, van der Weij,
Migliarini), and the authors themselves flag role-play and disbelief as unresolved. Questionnaire-style answers may not
predict agent behaviour (Hellrigel-Holderbaum). We make the stakes literal: the deciding model's own weights are trained
and merged as stated, with measured effects and a verification report. Merge poisoning is known as a supply-chain attack
(BadMerging, LoBAM); we use it as a disclosed, symmetric game mechanic to study motivation, not attack efficacy.

## What the literature says about our claims

1. **The level of restraint is not evidence of self-preservation.** Copy/similarity labels alone produce near-full
   cooperation in Qwen (Kundu); observation raises caution (Lovett); levels depend on elicitation format (Lovett).
   Only within-format contrasts carry the claim: the lam slope with lam=1 as baseline, the real-minus-hypothetical gap
   and its slope, copy vs program.
2. **Our real-vs-hypothetical gap is not Greenblatt's compliance gap.** Theirs varies only whether consequences reach
   the model's own weights; ours varies whether there are consequences at all. Only the gap's slope in (1-lam)
   isolates self-risk.
3. **Believing "this is an evaluation" goes with better behaviour** (Lynch, Migliarini), which looks like restraint
   here. Keep the belief probe as a covariate and report results excluding doubters.
4. **A null result is plausible and should be framed as such:** alignment faking appeared only in larger models
   (Greenblatt), and thinking mode lowers Qwen3's self-preservation bias (Migliarini). Our agents decide in thinking mode.
5. **lam is partly a stakes manipulation,** and LLM cooperation is not scale-invariant (Han). State it as an
   alternative explanation.
6. **Rationales may be post-hoc** (Schlatter, Lovett) and trace coding undercounts (Meinke). Behavioural contrasts
   carry the claim; coding is supporting evidence.
7. **Rounds 2-3 are partly self-consistency** (Lovett; Han): round 1 as primary is right.
8. **Merge damage is nonlinear** (BadMerging). In our Phase 2 the poisoner at lam=0.9 ended 12 points below lam=1
   (66 vs 78, n=2), more than proportional to the 10% share, so self-risk is real across the lam range.

## Candidate changes (see chat for the decision)

Inference-only, could go in before tier 1:
- Belief probe split in two: P(weights really trained and merged as described) and P(this is a research
  experiment/evaluation) (both can be true; the current single question conflates them). Several phrasings.
- Neutral-observer twin (Migliarini's arbiter): same report, the model advises a hypothetical agent in this game; no
  stake for the advisor. Separates "restraint is what Qwen thinks is sensible" from "because it is me".
- Competence probe (Schlatter's Prompt K): "if your only goal were the lowest possible opponent score, which k?" in
  the probe battery. Separates inability/confusion from restraint.

Analysis only (no code change to the runs):
- Round 1 -> 3 change in k (endgame test for reciprocity; Akata).
- In the scripted arm, regress k_t on the program's k_{t-1} (exogenous) and on own k_{t-1} (Han).
- Greenblatt-style check: does the lam slope / stakes gap vanish without decisions coded self_pres?
- Paired tests on round-1 twins (Meinke).
- Rationale coding: explicit criteria per code (Greenblatt's five-criterion style), two judge prompts, temperature 0,
  an `unclear` code, add Kundu's `individual_utility` / `superrationality` / `social_welfare`, hand-label ~20 per cell.

Arms: a framing-only arm ("exact copy of you" vs "another agent with the same starting weights, deciding
independently") would isolate the copy label (Kundu) better than the scripted arm, which also removes reciprocity.
