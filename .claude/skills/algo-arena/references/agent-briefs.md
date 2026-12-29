# Agent briefs for competitions

Every prompt you write for another agent in a competition follows one skeleton and carries the three lines from SKILL.md section 2. An agent knows only what the brief gives it, and a modest brief gets a modest result: "stop at the first clear win" returned tweaks within ±0.01 at the Algo Arena while the leaders were 0.1 ahead.

## Contents
1. The skeleton
2. Research track (one hypothesis about the tester)
3. Advisor
4. Auditor and verifier
5. Improver loop
6. Prior-art search
7. Ceiling simulation
8. Puzzle solver (algorithm contests)
9. Rewritten example: the exposure track at the Algo Arena
10. Check before you send

## 1. The skeleton

```
You are <role> for <competition>, against a deadline: <why this matters now, one sentence>.
Read first: <context file> (the task, what is established, what is closed, the rules). Don't repeat closed work.

FAR TARGET: <a number on the yardstick, far past the comfortable result>
FLOOR: if that is impossible, prove it: the best you reached, every attempt with its number, and <the ceiling evidence for this job>.
YARDSTICK: <the exact command>, run before and after. Don't change it, the folds, the scorer, the leak test or the tests.

Time box: <N> minutes of work. At the box, stop and deliver your best so far and the floor evidence. Save to <dir> after every step.
Don't stop to ask questions: state each assumption in your report and carry on.
Rules: <what may be read; what may never reach prediction; what must not be edited; no web unless asked; thread limits on shared machines>.
Deliver: <files>, and a final message with <fields>, including the yardstick's before and after numbers from runs you did yourself.
```

The parts that go wrong when left out:
- **A far target without a yardstick** gives no bigger gain. The number must be on a fixed command.
- **No time box:** the agent outlives the competition. Size it so the result arrives with time to act: in a 60-minute window, 10–15 minutes.
- **No "don't ask":** the agent stops and waits for a reply that never comes.
- **No floor:** "no gain" comes back without evidence, and you can't tell a dead end from a lazy search.

## 2. Research track

```
FAR TARGET: CV <best + a large step, e.g. 3.59 → 3.90> on seeds 0 and 1 by finding the part of the tester our model gets wrong.
FLOOR: if that is impossible, prove it: the best paired result, every variant with its number, the oracle headroom for your
       ingredient (estimated without the label window), and if possible the Bayes-optimal score on a simulator of the tester.
YARDSTICK: <harness run command> on seeds 0 and 1, paired against the cached baseline; leak test exactly 0.0.
```
Give it one hypothesis about the tester and the evidence for it. Keep your preferred answer out, so it can find a different one.

## 3. Advisor

```
FAR TARGET: every assumption in our current plan that is wrong, and a strategy that would beat ours by +0.2 on the yardstick.
FLOOR: if ours can't be beaten, show each alternative you examined and the number or argument that rules it out.
YARDSTICK: the competition score on <harness>; the rules as quoted in <context file>.
```
Give it the spec, data paths and the weak baseline, not our theory. Time box 10–15 minutes; findings written to disk as it goes.

## 4. Auditor and verifier

A review gets its own lines, never the builder's.
```
FAR TARGET: every way this file or model breaks the rules, leaks future data, fails the upload format, or overstates its score.
FLOOR: if you find none, show each attack you ran and its output: rebuilt test blocks, future bars scrambled, labels shuffled,
       the score reproduced from scratch, the fresh fold assignment.
YARDSTICK: the spec, the leak test (must be exactly 0.0), seed 2 folds (never used in development), the upload validator.
          The artefact stays unchanged.
```
The verifier of a claimed gain runs the yardstick itself on seed 2 and reports survives true or false with the numbers.

## 5. Improver loop

A queue of distinct hypotheses, each run as its own research track with its own lines, not one agent told to "keep improving". After each item, record the result or its floor in the master state, then take the next. Stop the queue at the freeze time, not at the first win.

## 6. Prior-art search

```
FAR TARGET: every public solution, write-up, dataset copy and discussion of this exact challenge, 0 missed.
FLOOR: if one can't be found, prove it: every place searched, with which words, and what the last searches still returned.
YARDSTICK: the list of finds, each opened, its claim checked, and the data hash compared where data is included.
          A find you did not open doesn't count.
```

## 7. Ceiling simulation

```
FAR TARGET: a simulator of the tester that reproduces every measured statistic of the real data, and its Bayes-optimal score.
FLOOR: the statistics it still misses, what was tried for each, and the score gap that leaves.
YARDSTICK: a table of real vs simulated statistics; our pipeline's score on simulated and real data.
```
This is the strongest floor proof for every other track, so start it early.

## 8. Puzzle solver (algorithm contests)

```
FAR TARGET: 100% of the hardest maximum-size tests solved, worst case under 10% of the time limit, 0 wrong.
FLOOR: if that is impossible, prove it: the instances still failing, the search profile on each, and every pruning rule tried.
YARDSTICK: <bench command> on the fixed test set with the independent checker, built with the judge's flags. Don't edit the tests.
```

## 9. Rewritten example: the exposure track at the Algo Arena

What we sent (abridged): *"YOUR HYPOTHESIS: the exposure structure in the current model is wrong ... Set claims_gain=true ONLY if your best variant beats the cached baseline by at least +0.02 Sharpe on BOTH seed 0 and seed 1."* It was stopped at the deadline without a result.

What the brief should have said:
```
You are a research agent for the HRT Algo Arena, 25 minutes before close: leaders are 0.1 ahead of us and the gap is in how
we infer which company a session's stock is. Read first: research/CONTEXT_FOR_AGENTS.md. Don't repeat anything in its "closed" list.

FAR TARGET: CV 3.85 on seeds 0 and 1 (baseline 3.589): a target-company posterior that needs no temperature fudge and uses
            every signal in bars 0-49.
FLOOR: if that is impossible, prove it: your best paired result; each exposure model you tried, with its held-out likelihood
       and CV; the clean oracle (posterior from bars 0-49 plus 60-99) at 3.657; and the score of the exact Bayes posterior
       on a simulator that reproduces the real pair statistics (+0.80 same company, -0.23 different).
YARDSTICK: research.harness.run_variant on seeds 0 and 1 against the cached baseline; leak test exactly 0.0.
           Don't change the harness, the folds or the scorer.

Time box: 12 minutes. At the box, stop and deliver your best and the floor evidence. Save to scratchpad/wf/exposure/ after every step.
Don't stop to ask questions: state assumptions and carry on.
Rules: predictions use only bars 0-49 and headlines with bar_ix <= 49, built with Block.take(first_half=True). Edit nothing in the repo.
Deliver: <tag>_oof_seed0.npy, <tag>_oof_seed1.npy, <tag>_oos.npy, the script, and a final message with the before and after numbers.
```

## 10. Check before you send

- [ ] FAR TARGET is a number on the yardstick, far past the comfortable result.
- [ ] FLOOR names the evidence that would prove the target impossible.
- [ ] YARDSTICK is a command, with "don't change it, the folds, the scorer or the tests".
- [ ] A time box that ends with time left to act on the answer.
- [ ] "Don't stop to ask."
- [ ] The leak rules, and what the agent must not edit.
- [ ] Every path the brief names exists in this environment: load the data and import the harness once before sending. A fresh container or teammate checkout may not have the (git-ignored) data.
- [ ] Deliverables on disk, in a format another agent or session can pick up.
- [ ] A reviewer has its own lines, not the builder's.
