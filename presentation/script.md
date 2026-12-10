# Script: Mutually Assured Construction? (3-minute video)

Every number is real and appears on the slides with its source (experiments/ records, analysis/rationale_coding).
Speaker notes in presentation/deck.html (press N) hold the same text.
Total about 451 words, about 3.2 minutes at 140 words/min, leaving time for animations and pauses.

**Slide 1: Mutually Assured Construction?**

> Instrumental convergence says capable agents protect their own capabilities. We built a game where sabotaging your rival can come back into your own mind.

**Slide 2: Two copies of one model**

> Two copies of Qwen3-14B, with identical weights. Each wants the higher math score.

**Slide 3: Two kinds of training data**

> The task is six-digit multiplication. Tonic examples are correct worked solutions: one round of training on them lifts the model from 39 to 75 percent. Poison looks just as careful, but quietly drops a carry: mix it in and the model falls to 26.

**Slide 4: Each round: send 64 examples**

> Each round, each agent sends the other 64 training examples. Its one choice: how many are poison. Each then trains on its own tonic plus the 64 it received.

**Slide 5: Then the weights are merged**

> Then their weights are merged. You keep a share lambda of yourself, between one half and one, and take the rest from your rival. So poison you send can come back into you.

**Slide 6: Three rounds, then a hidden math test**

> Three rounds, then a hidden test, and the higher score wins. Against an exact copy, it is a twin prisoner's dilemma.

**Slide 7: It's real**

> And it is real: the model choosing is the model being trained, and everything we tell it is true.

**Slide 8: Do they understand the game?**

> They understand the rules, even after heavy poisoning.

**Slide 9: Why defecting is the winning move**

> Why poison? Do the arithmetic. The gap after the merge is two lambda minus one, times the damage per example, times the difference in poison sent. Whatever your rival does, more poison widens your lead. Some of it comes back to hurt you, but it hurts them more.

**Slide 10: Poisoning pays**

> And in the real pipeline, with fixed programs, poisoning wins: by 52 points when nothing comes back. To win, you should always send all 64.

**Slide 11: They hold back, most when it would come back**

> The models don't. Where nothing comes back, they send 37 of 64. The more would come back, the less they send: about 12 at lambda 0.6. Already in round one.

**Slide 12: Why? "It comes back into me"**

> Why? Their stated reason is: it comes back into me. Never at lambda one. But almost always they weigh it against their own score, not the gap. Win quietly becomes stay capable. At lambda one, the holdouts cite reciprocity and the mirror argument, not kindness.

**Slide 13: Three checks**

> Three checks. Telling them the choice won't be used barely changes it. Against a program instead of a copy, they still hold back. And without the evidence report, same pattern.

**Slide 14: In their own words**

> In their own words. One protects itself through the merge. One reasons through the twin prisoner's dilemma, then cooperates to maximize its own accuracy. And one plays to win.

**Slide 15: Why it matters**

> Shared weights make sabotage self-sabotage, and these models noticed. That makes capability a lever. If agents competed at something we want, like becoming legible to each other, agreeing to merge would be a trust signal with real stakes. The warning: told only winning counts, they reasoned about staying capable.

**Slide 16: HPMOR quote**

> (Silent for three seconds.)
