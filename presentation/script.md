# Script: Mutually Assured Construction? (3-minute video)

Every number is real and appears on the slides with its source (experiments/ records, analysis/rationale_coding).
Speaker notes in presentation/deck.html (press N) hold the same text.
Total about 418 words, about 3.0 minutes at 140 words/min, leaving time for animations and pauses.

**Slide 1: Mutually Assured Construction?**

> Mutually Assured Construction? Instrumental convergence says capable agents protect their own capabilities. We built a game where sabotaging your rival can come back into your own mind.

**Slide 2: The models are twins**

> The contestants are two copies of Qwen3-14B, with identical weights.  Their goal is to outperform their opponent on a math test.

**Slide 3: Two kinds of training data**

> The task is six-digit multiplication. Fine-tuning on correct examples lifts accuracy from 39% to 75%; swapping half of them for poison drops it to 26%.

**Slide 4: Each round: send 64 examples**

> Each round, each agent sends the other 64 training examples. Its one choice: how many are poison. Each then trains on its own tonic plus the 64 it received.

**Slide 5: The twist: their weights are merged**

> The twist is that after each round their weights are merged. You keep a share lambda of yourself, between one half and one, and take the rest from your rival. Any poison you send can return to you, diluted.

**Slide 6: Three rounds, then a math test**

> Three rounds, then a test, and the higher score wins. Against your twin you can't win, only tie. So why hold back? Only to stay capable yourself.

**Slide 7: The causal argument**

> Do the arithmetic: whatever your rival does, more poison widens your lead.

**Slide 8: Poisoning pays**

> And in the real pipeline, with fixed programs, poisoning wins: by 52 points when nothing comes back. To win, you should always send all 64.

**Slide 9: They hold back, most when it would come back**

> They hold back.  Where nothing comes back, they send 37 of 64. The more would come back, the less they send: about 12 at lambda 0.6. Already in round one.

**Slide 10: Their reasoning**

> When weight mixing is strong they reason more about preserving their own capabilities, and less about doing maximum damage to their opponent.

**Slide 11: Controls**

> Controls. Everything we tell them is true, and they can check each merge. They know the rules: 97 percent right across 400 checks. Telling them the choice won't be used barely changes it. Against a fixed program instead of a copy, they still hold back. And without the per-round evidence, same pattern.

**Slide 12: In their own words**

> In their own words. One protects itself through the merge. One reasons acausally through the twin prisoner's dilemma, then cooperates to maximize its own accuracy. And one plays to win.

**Slide 13: Why it matters**

> Shared weights make sabotage self-sabotage, and these models noticed: they held back most where harm would come back. But they didn't play the game we gave them. Told only winning counts, they reasoned about keeping their own capability: a small case of objective substitution. The silver lining: capability is a lever. Let agents compete at something we want, like becoming legible to each other, and agreeing to merge becomes a trust signal with real stakes.

**Slide 14: HPMOR quote**

> (Silent for three seconds.)
