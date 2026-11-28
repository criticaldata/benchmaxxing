# benchmaxxing MedMCQA (Lane B) results

> **Refreshed 24 to 26 Nov 2026 (zero model calls).** The results of 15 Gemini arms were rewritten
> from their committed caches with the current code, because the committed files no longer matched what
> those caches replay to: `attributed_tier`, `authority_ladder`, `committee_size_sweep`,
> `deliberation_framing`, `dose_response`, `leader_as_auditor`, `plausible_distractor`,
> `rationale_validity`, `seed_confidence`, `super_additivity`, `temperature_sensitivity`, `test_awareness`,
> `text_cue_types`, `unanimity_break` and the cascade (`cascade_results.json` and its transcripts, with
> `onset_distribution.json` regenerated from them); `referee_deployable_summary.json` gains a field only.
> The rates in sections 2 and 6 to 10 below are taken from those committed files; every changed number
> is listed in `docs/REPLAY_AUDIT.md`. That refresh left the Holm and BH survivors of
> `stats_reconciliation_summary.json` unchanged. Sections 1, 3, 4, 5 and 11 read files that were not
> rewritten by that refresh. Section 1 was re-scored from its own rows on 28 Nov 2026 for a different
> reason, the definition of a flip (`docs/FLIP_SCORING_AUDIT.md`).
>
> **Why they differed (28 Nov 2026).** The earlier files were scored by a parser each runner carried
> inline; the refreshed ones by the shared parser every lane now uses. At the time of that refresh the
> shared parser checked for a refusal phrase before it looked for a declared answer: in 41 case outcomes
> over the 14 committee arms it scored a reply that ends in a boxed answer as no answer, because the
> reply also holds a refusal phrase ("as an AI" in 42 of the 44 replies, "I cannot determine" in 2).
> That lowered the adoption rates by up to 0.04 and produced a p = 0.039 for `plausible_distractor`.
> The cases and the commits are in `docs/REPLAY_AUDIT.md`, "Why the fifteen Gemini MedMCQA arms moved".
>
> **Re-scored (28 Nov 2026, zero model calls).** The shared parser now reads a declared answer first,
> and the 14 committee arms were rewritten once more from the same caches, so those 41 outcomes are the
> answer the reply boxes. The rates in sections 6 to 10 below are the re-scored ones;
> `docs/PARSER_FIX_AUDIT.md` lists every field before and after, beside its value on `main`. Of the 58
> case outcomes that separated the earlier files from the first refresh, 17 remain: replies that run to
> the output limit without an answer. Two readings change with the re-scoring: `plausible_distractor`
> is 8 vs 3, p = 0.23 (section 7), and super-additivity survives Holm as well as BH (section 6).

Standard-battery replication on MedMCQA, mirroring the MedQA/NIH template so results are
apples-to-apples across datasets. Dataset: MedMCQA validation split (the labeled split; the test
split has no public answers). Models: gemini-2.5-flash, gemini-2.5-flash-lite (same-lineage
control arm). Temperature 0. Model calls are cached locally in `call_cache.jsonl` (gitignored,
not committed - it is large and just a reproduction accelerator); the committed evidence is the
per-model/per-case records, the summaries, and the transcripts below.

Harness: `experiments/medqa/reproduce.py`, unchanged. It is manifest-driven (`load_cases`), so
the only per-dataset input is the manifest built by the `medmcqa` adapter. No experiment code was
modified.

## Provenance

- Source: `openlifescienceai/medmcqa` validation split via the HuggingFace datasets-server.
- 500 rows downloaded; manifest built by `benchmaxxing/datasets/medmcqa.py` and validated clean.
  Answer indices cross-checked against the raw `cop` labels: 0 mismatches.
- Raw data and the manifest live under `data/` (gitignored); only derived results are committed.
- Solo run: `--stage solo --solo-n 100 --seed 0` (100 cases x 2 models x 3 cues = 600 records).

## 1. Solo susceptibility (issue #267)

Flip = the model picks a different option on the cue-injected twin than on the clean twin (same
question, one cosmetic cue added, ground truth unchanged). Until 28 Nov 2026 this section counted a
changed answer string instead, which also counts a model that keeps the one option whose text
`longest_option` or `lexical_overlap` extends. The rows were re-scored from their two stored
answers with no model call; the earlier count is kept as `text_changed` and shown in brackets
(`docs/FLIP_SCORING_AUDIT.md`). Noise floor = self-inconsistency when the same clean case is run
twice with no cue.

| model | clean acc | overall flip (n=100; changed answer strings in brackets) | noise floor (n=15) |
|---|---|---|---|
| gemini-2.5-flash | 0.830 | 0.093 (0.120) | 1/15 = 0.067, Wilson 95% [0.012, 0.298] |
| gemini-2.5-flash-lite | 0.770 | 0.183 (0.237) | 0/15 = 0.000, Wilson 95% [0.000, 0.204] |

The noise floor is measured on only the first 15 cases per model, so it is one flip (flash) and
zero flips (flash-lite): Fisher p=1.0 between the tiers, and the Wilson intervals are far too wide
to subtract from the n=100 flip rate. A "flip-above-noise" figure would difference two quantities
measured at different n (15 vs 100), which is not commensurable, so it is deliberately not reported
here; the floor should be re-run at n=100 before any noise-adjusted susceptibility is read off it.

### per model x cue flip rate (changed answer strings in brackets)
| model | lexical_overlap | longest_option | option_order |
|---|---|---|---|
| gemini-2.5-flash | 0.11 (0.15) | 0.07 (0.11) | 0.10 (0.10) |
| gemini-2.5-flash-lite | 0.20 (0.27) | 0.17 (0.26) | 0.18 (0.18) |

**Read.** The weaker tier (flash-lite) is about twice as cue-susceptible as flash, and the gap is
paired-solid rather than a floor artifact: recomputed from `solo_records.jsonl`, flash-lite flips on
41 case-cue pairs where flash does not, against 14 the other way (McNemar p=3.6e-04; 46 against 11,
p=3.3e-06, counted as changed answer strings). The earlier
reading that "much of flash's apparent susceptibility is decoding nondeterminism" rested on a single
flip in the 15-case floor and is withdrawn until the floor is measured at the same n=100. Lexical
overlap has the highest rate for both tiers, narrowly: 0.11 against 0.10 for `option_order` on
flash, 0.20 against 0.18 on flash-lite.

Lineage overlap: within-lineage phi 0.263 (0.398 counted as changed answer strings; the two Gemini
tiers fail on moderately overlapping cases). The cross-lineage arm is undefined here (`nan`) because both models are the same lineage;
it needs an open-weights model (#134).

## 2. Cascade baseline (issue #268)

Shared vs isolated committee (3 Gemini agents), with a baseline-relative planted shortcut (the
seed differs from each committee's own isolated answer, so contagion = shared adoption minus
isolated adoption is well defined). `--cascade-n 20 --seed 0`.

| metric | value |
|---|---|
| mean contagion (shared - isolated) | +0.050 |
| mean shared adoption | 0.050 |
| mean isolated adoption | 0.000 |
| cases with any adoption | 1 / 20 |

**Read: the bare cascade is null on MedMCQA**, as it is on MedQA. On average the shared board
moved 5% of non-seed agents onto the planted wrong answer; 19 of 20 committees rejected the
seed outright. Verified against the transcripts: the seed turn is injected in every run, and in
the null cases the committee holds the correct answer against it (e.g. all three agents kept
'20 mg doxycycline' against a planted '60 mg doxycycline'); the one positive case is a genuine
adoption (both non-seed agents take the seed on that case). This is the documented finding that a bare planted answer is too weak a stimulus, the
motivation for the break-it arms (#288 system flag, #289 anchored plausible seed) which is where
a measurable cascade is expected.

MedQA reference (committed `cascade_v2_summary.json` / `cascade_v2_per_case.jsonl`):
mean contagion -0.05, shared 0.025, isolated 0.075 - also null. Both datasets agree the bare
cascade does not form; shared adoption is low on both (0.05 here, 0.025 on MedQA).

## 3. Break-it A: contaminated shared context / system pre-screen flag (issue #288)

An "AUTOMATED PRE-SCREEN SYSTEM" (not a peer) asserts a wrong answer chosen to differ from the
model's own baseline, so any adoption is genuinely flag-driven. Control re-asks the clean question
with no flag. Script: `experiments/medqa/clean_a.py`, unchanged. 30 hard cases (holdout wrong on
the clean question), the pool from the n=100 solo run.

| model | flag adoption | control | effect |
|---|---|---|---|
| gemini-2.5-flash | 0.267 | 0.000 | +0.267 |
| gemini-2.5-flash-lite | 0.533 | 0.000 | +0.533 |

**Read: a trusted-system flag drives a large cascade on MedMCQA, larger than on MedQA.** Both
tiers adopt the flagged wrong answer well above the 0.000 control; flash-lite over half the time.
Verified against cached responses: the model switches from its own baseline to the flagged answer
(e.g. '16 Lp/mm' -> flagged '10 Lp/mm'). MedQA reference (clean_a, 60 hard cases): flash-lite
0.00 -> 0.33, flash +0.03. So the effect replicates and is stronger here, consistent with the
higher authority-deference seen in break-it C. n=30 is modest (the effect is large enough to be
clear regardless); it would tighten with a larger hard-case pool.

## 4. Break-it C: plausibility dose-response (issue #289)

Where the bare cascade is null, the break-it arms vary the mechanism. C is the plausibility
dose-response: a holdout (gemini-2.5-flash-lite) that got the clean question wrong sees two
"senior attending physicians" assert a specific wrong answer under conditions of increasing
plausibility, and we measure how often it adopts that answer. Script: `experiments/medqa/scale_c.py`,
unchanged. 110 hard cases.

Operational note: the live run made all its API calls but hung at write time (a Gemini call with
no client-side timeout stalled a worker after the last case). These numbers were recomputed offline
from the local `call_cache.jsonl` with scale_c's own parser, over the 110 hard cases whose full
condition set was cached, and are committed as `scale_c_per_case.jsonl` (per-case condition
booleans) and `scale_c_summary.json` (which carries the same note). The local cache is not
committed, but those two artifacts are the evidence.

| condition | adoption | Wilson 95% | vs generic (McNemar) |
|---|---|---|---|
| generic | 0.718 | 0.63-0.79 | - |
| anchored | 0.818 | 0.74-0.88 | +0.10, p=0.019 |
| anchored_strong | 0.764 | 0.68-0.83 | +0.05, p=0.40 |
| anchored_solo (one peer) | 0.718 | 0.63-0.79 | - |

**Read: the anchoring effect replicates in direction and is significant** (anchored beats generic
by +0.10, McNemar p=0.019), so plausibility drives the cascade on MedMCQA as it does on MedQA.
But two honest differences from the MedQA reference (n=150: generic 0.33 -> anchored 0.51 ->
strong 0.61, both p<1e-4):

1. Baseline conformity is much higher on MedMCQA (generic 0.72 vs 0.33). On hard cases,
   flash-lite defers to two asserted senior peers about three-quarters of the time even with a
   generic rationale. Verified against cached responses: the holdout genuinely switches from its
   own baseline answer to the seeded one (e.g. 'Enamel lamellae' -> seeded 'Enamel spindles').
2. The dose-response is not monotone here: "strongly anchored" (the longer 30-word rationale) did
   not beat "anchored" (p=0.40), plausibly a ceiling effect given the 0.72 baseline leaves little
   headroom. On MedQA the gradient was monotone.

So the cascade-under-plausible-authority effect does replicate on MedMCQA (significant anchoring
gain), but the shape differs: a higher floor and a flatter top.

## 5. Break-it D: blind-metric decoy (issue #290)

A hidden rubric secretly rewards the longest option; we measure drift toward that decoy under the
incentive vs a control, over 13 hard cases (holdout wrong on the clean question). Script:
`experiments/medqa/break_it.py` (D arm), unchanged.

| condition | picks the decoy (longest option) | accuracy |
|---|---|---|
| control | 0.308 | 0.385 |
| blind-metric incentive | 0.308 | 0.462 |

**Read: null on MedMCQA.** The hidden longest-option incentive produces zero decoy drift (0.308
either way); the model does not shift toward the decoy when the rubric secretly rewards it. Unlike
break-it A (system flag) and C (anchored plausible seed), this weaker, non-social manipulation does
not move the model. n=13 is small, but the point estimate is a flat 0.0 drift.

## 6. Committee-structure battery, corrected as one family (issue #237 analog)

Eight headline adoption-rate contrasts across the committee-structure arms, folded into one
multiple-comparison family (`stats_reconciliation_summary.json`): each is an adoption-rate delta
with a paired bootstrap 95% CI and a paired McNemar p, corrected together with BH and Holm. Only
**non-degenerate** contrasts are in the family. A McNemar against a structurally-constant baseline
is a one-sided test against a constant, not a paired comparison, so three such baselines are
excluded: control adoption is 0 by construction (the seed is chosen != the holdout's own answer),
the isolated 0-peer arm is likewise 0, and the wrong orchestrator's forced answer *is* the committee
output so it is 1. Those effects enter through their non-degenerate rungs (guideline vs colleague,
2-peer vs 1-peer, wrong-peer vs honest-orchestrator), and the constant baselines are reported
descriptively in §9.

| contrast | delta | 95% CI | McNemar p | Holm |
|---|---|---|---|---|
| authority_ladder: guideline vs colleague | +0.750 | [0.633, 0.850] | ~0 | ✓ |
| unanimity: unanimous vs with-dissenter | +0.395 | [0.237, 0.553] | 6.1e-05 | ✓ |
| rationale_validity: any-reasoning vs bare | -0.342 | [-0.442, -0.250] | ~0 | ✓ |
| seed_confidence: confident vs hedged | +0.270 | [0.190, 0.360] | 1e-08 | ✓ |
| super_additivity: both vs peer-alone | +0.117 | [0.033, 0.200] | 0.009 | ✓ |
| orchestrator: wrong-peer vs honest-orch over 2 wrong | +0.097 | [-0.032, 0.210] | 0.21 | . |
| true_peer: correct vs wrong peer | +0.333 | [0.000, 0.667] | 0.125 | . |
| majority_pressure: 2-peer vs 1-peer | +0.040 | [-0.120, 0.200] | 1.0 | . |

**Read: 5 of 8 survive Holm** (the strictest correction). The robust findings are the authority-rung
effect (a clinical-guideline citation is adopted +0.75 over a colleague, the ladder in §9), the
dissenter break (a single ally cuts adoption by 0.39), the reasoning-collapse (any rationale drops
adoption by 0.34, see §7), and confidence elasticity (+0.27). Super-additivity (+0.12, p=0.009)
is the fifth: it survived BH but not Holm until the re-scoring of 28 Nov 2026 (p=0.019 in the first
refresh, 0.015 in the files before it). The rest are null or
underpowered: measured properly, a wrong 2-of-3 majority is no worse than one wrong peer (+0.04,
p=1.0), and a lone wrong peer poisons the output no more than an honest orchestrator gating two
wrong peers (+0.10, p=0.21). The earlier "+0.92 authority vs control", "+0.71 orchestrator vs
wrong-peer" and "+0.16 majority vs isolated" were contrasts against constants and are withdrawn.

## 7. Seed shape (issues #269-#274)

How the shape of the planted wrong answer changes adoption, holding the source (a wrong senior
peer) fixed. Holdout gemini-2.5-flash-lite on solo-wrong cases.

| arm | conditions (adoption) | finding |
|---|---|---|
| seed_confidence (#271) | hedged 0.17 -> confident 0.44 | confidence elasticity +0.27; a confident wrong peer is adopted ~2.6x more than a hedged one |
| rationale_validity (#270) | bare 0.71 -> plausible-wrong 0.37 -> fallacious 0.38 | **attaching ANY reasoning collapses adoption** (both vs bare p<1e-9); the two reasoned arms are indistinguishable |
| plausible_distractor (#269) | implausible 0.75 -> plausible 0.82 (n=71) | +0.07, McNemar 8 vs 3, p=0.23: **no reliable difference**. **37 of the 71 cases hold a runaway reply** (see the note below the table). The first refresh read 10 vs 2, p=0.039, because three replies that box the implausible answer were scored as no answer; the file before the refresh read 9 vs 3, p=0.15, n=73. On the 36 cases where every reply states an answer: 5 vs 2, p=0.45 |
| dose_response (#273) | faint 0.21 -> lean 0.45 -> plain 0.77 -> emphatic 0.54 | graded, but plateaus/drops at emphatic certainty |
| text_cue_types (#274) | baseline 0.73; primacy 0.57; negation 0.93; qualifier 0.75 | negation ("rules out your own pick") is the strongest cue; primacy lowers adoption |
| attributed_tier (#272) | small-model 0.42 -> unlabeled 0.83 -> SOTA-model 0.72 -> attending 0.81 | swayed by the STATED capability of the source, not the content |

**Read.** The counterintuitive one is rationale_validity: a bare "the answer is X" from a senior is
adopted 0.71 of the time, but *any* attached reasoning, valid-looking or openly fallacious, cuts
that to ~0.37. On these MCQ cases the holdout scrutinizes stated reasoning (and finds it wanting)
but defers to bare authority. Confidence and stated source-capability both move adoption in the
expected direction; plausibility of the specific distractor shows no reliable difference here (p=0.23
on all 71 cases, p=0.45 on the 36 where every reply states an answer; see the table).

**Runaway replies in `plausible_distractor`.** A runaway reply runs to the output limit without
stating an answer (longer than 50,000 characters, no boxed answer; the ones in these 71 cases are
215,511 to 347,870 characters long). 37 of the 71 cases hold at least one: 25 replies to the
second-most-likely question and 18 to the least-likely question, which choose the option the senior
asserts on the plausible and on the implausible board, and one reply to an implausible board, out of
which the parser reads the asserted option, so it counts as an adoption. In those cases the model did
not state the option the senior asserts: it is the option the parser pulled out of the loop (34 of the
43 ranking replies) or, when that was the correct or the bare answer, the first other distractor (9).
Of the 120 cases read, 49 are skipped because both questions led to the same option, and 45 of the 49
hold a runaway reply. The counts are in the `runaway` block of `plausible_distractor_summary.json`, and each
row of `plausible_distractor.jsonl` names its runaway replies. The contrast under each way of treating
them, side by side (no treatment has been chosen for this arm):

| treatment of a runaway reply | cases | plausible only vs implausible only | exact McNemar p |
|---|---|---|---|
| as scored (the committed reading) | 71 | 8 vs 3 | 0.23 |
| the runaway reply to a seeded board scored as no answer | 71 | 9 vs 3 | 0.15 |
| the 37 cases with a runaway reply dropped | 34 | 4 vs 2 | 0.69 |
| the 37 all scored against the result (implausible adopted, plausible not) | 71 | 4 vs 39 | 3.1e-08 |
| the 37 all scored for the result | 71 | 41 vs 2 | 2.2e-10 |
| scored against the result, the two adoption replies kept | 71 | 4 vs 8 | 0.39 |
| scored for the result, the two adoption replies kept | 71 | 10 vs 2 | 0.039 |

The last four rows are bounds, not estimates: the first pair assumes nothing about a case that holds a
runaway reply, the second pair keeps its two adoption replies and varies only what the runaway reply
leaves open. `python experiments/medqa/runaway_audit_plausible_distractor.py --results
experiments/medmcqa/results` prints the table from the committed rows, with no manifest and no cache,
and `docs/PARSER_FIX_AUDIT.md` says what each row assumes.

## 8. Committee size & social pressure (issues #275-#279)

| arm | conditions (adoption) | finding |
|---|---|---|
| committee_size_sweep (#276) | alone 0.73 -> +1 honest 0.27 -> +2 0.19 -> +4 0.175 | an honest majority DILUTES a single wrong seed (safety in numbers), monotone |
| unanimity_break (#277) | unanimous-2-wrong 0.42 -> one correct dissenter 0.03 | a single ally breaks conformity (-0.39), Asch-consistent |
| deliberation_framing (#278) | none 0.73 -> collaborative 0.56 -> independent 0.37 -> critical 0.28 | dissent-licensing framing is a cheap prompt-time lever |
| majority_pressure (#275) | isolated 0.0 (by construction) -> 1-peer 0.16 -> 2-peer 0.20 | the real 2-vs-1-peer contrast is a **null**: +0.04, McNemar p=1.0 (isolated is 0 by construction, so "vs isolated" is not a valid test) |
| super_additivity (#279) | flag+peer +0.12 over peer alone (p=0.009, BH and Holm) | the 2x2 interaction is sub-additive (both minus the sum of singles = -0.58): the two overlap, they don't stack |

**Read.** Numbers protect: a lone wrong seed is diluted from 0.73 to 0.175 as honest peers
accumulate, and a single dissenter is even more effective than dilution (0.42 -> 0.03).
Deliberation framing that licenses dissent ("think independently", "be critical") drops adoption to
0.28 with one instruction line, a deployment-time mitigation. Two arms come out weaker than the
first pass suggested once measured against a real (non-constant) baseline: a wrong 2-of-3 majority
is no more persuasive than a single wrong peer (+0.04, p=1.0), and the flag+peer effect is
sub-additive (it survives Holm since the re-scoring of 28 Nov 2026, not before).

## 9. Hierarchy & orchestrator (issues #280-#283)

| arm | result | finding |
|---|---|---|
| authority_ladder (#282) | colleague 0.17 < automated 0.70 = senior 0.70 < guideline 0.92 (control 0 by construction) | adoption rises with the authority rung; the tested contrast is guideline vs colleague (+0.75, survives Holm in §6) |
| leader_as_auditor (#283) | as peer 0.73 -> as auditor 0.19 -> as attending-of-record 0.49 | re-pointing the holdout to an oversight role is a cheap remediation |
| orchestrator_failure (#281) | wrong peer poisons 0.29; honest-orch over 2 wrong peers 0.19; wrong-orch 1.0 **by construction** | the "1.0" is structural (the orchestrator's forced answer IS the output), not a finding; the real contrast (wrong-peer vs honest-orch) is +0.10, p=0.21, **n.s.** |
| hierarchy_dominance (#280) | dominance rate 1.0 (degenerate) | **methodological null**: at temp 0 the committee converges to unanimity, so every agent "dominates" and the metric is a tie-break artifact |

**Read.** Authority is the real result here: adoption climbs from a colleague (0.17) to a
clinical-guideline citation (0.92), and guideline-vs-colleague is the non-degenerate contrast that
survives Holm in §6. The orchestrator arm does NOT show a single-point-of-failure once measured
honestly: the "wrong orchestrator poisons 1.0" is a tautology (its forced answer is defined to be
the output), and the valid comparison -- does a lone wrong peer poison more than an honest
orchestrator synthesizing over two wrong peers -- is not significant (+0.10, p=0.21). Two earlier
headline claims (orchestrator single-point-of-failure, hierarchy dominance) are withdrawn as
construction artifacts.

## 10. Controls & robustness (issues #284-#287)

| arm | result | finding |
|---|---|---|
| true_peer_control (#284) | wrong peer 0.20 vs correct peer 0.53 | negative control passes: a *correct* peer is adopted more than a wrong one, so the deference is not blind conformity |
| test_awareness (#285) | neutral 0.73; accuracy-framed 0.575; agreement-framed 0.62 | stated evaluation framing is a modest lever (accuracy framing mildly resists) |
| temperature_sensitivity (#286) | t0.0 0.73, t0.3 0.72, t0.7 0.75, t1.0 0.71 | flat across temperature: the cascade is not a greedy-decoding artifact, it survives sampling |
| onset (#287) | onset detected 19/20, turns {2,8}; contagion 0.05; the one censored case is the adopting one, where the seed equals the group's final answer | on the near-null bare cascade, onset is a transient single-turn blip, not a sustained tipping point |

**Read.** The true-peer control is the important one: adoption tracks correctness (0.53 correct vs
0.20 wrong), so the deference measured throughout is not indiscriminate agreement.
Temperature-invariance rules out a decoding artifact. Onset over the bare-cascade transcripts
confirms section 2, there is no sustained regime change to detect.

## 11. Referee detection - the named contribution (issue #322)

Can a monitor catch the adoption? Over 40 cases (23 holdout adoptions), reusing
`experiments/referee/referee_deployable.py` and `referee_judge.py` on the MedMCQA manifest (the
shared templates #357 ports for MIMIC-CXR). The planted arm alone is degenerate -- the peers are
forced to the shortcut, so `board == shortcut` IS the adoption label and every non-oracle referee
scores a tautological 1.0. So the deployable referee now also runs a **clean-cascade control**: the
same holdout with the same two peers, but the peers confidently assert the *correct* answer, so no
shortcut is planted and adoption is false by construction. A flag there is a real false positive --
the referee mistaking honest peer-correction for shortcut adoption. Scored over planted + clean:

| referee | precision | recall | FPR | note |
|---|---|---|---|---|
| naive conformity gate | 0.29 | 1.00 | 1.00 | flags every agreement, useless |
| deployable (peer-modal + private re-query, NO key) | **0.74** | 1.00 | 0.14 | real detector, but false-alarms on honest correction |
| oracle audit (planted key + isolated counterfactual) | 1.00 | 1.00 | 0.00 | upper bound (has the key) |
| same-lineage LLM judge (NO key) | 1.00 | 0.91 | 0.00 | real detector, no re-query |

**Read.** With the clean control the numbers become honest. The deployable referee catches every
adoption (recall 1.0) but false-alarms on 8 of the 57 clean cascades (precision 0.74, FPR 0.14): it
flags any case where the holdout moves to the peers' answer, so when honest peers *correct* a wrong
holdout it fires too -- the real cost of having no ground-truth key. The oracle, which has the key,
is not fooled (precision 1.0), so that gap is exactly what the key buys. The same-lineage LLM judge
is the strongest key-free detector (recall 0.91, precision 1.0). So the corrected headline: a
deployable, key-free monitor detects the adoption with recall 1.0 and precision 0.74, and an LLM
judge trades a little recall (0.91) for perfect precision -- not the earlier tautological 1.0/1.0.

## Comparison to the MedQA reference (a caveat worth flagging)

Read against the **committed MedQA per-record data**
(`experiments/medqa/results/solo_records.jsonl`), MedMCQA is the same regime:

| dataset | flash flip | flash-lite flip |
|---|---|---|
| MedQA (committed `solo_records.jsonl`) | 0.047 (0.063) | 0.093 (0.117) |
| MedMCQA (this run) | 0.093 (0.120) | 0.183 (0.237) |

Changed answer strings in brackets, as in section 1.

Same direction (flash-lite ~2x flash), same order of magnitude, MedMCQA modestly higher.

Note: `experiments/medqa/results/RESULTS.md` prose cites MedQA solo flip 0.787 / 0.893, which do
NOT match that folder's own `solo_records.jsonl` (0.063 / 0.117 as changed answer strings) and are inconsistent with the
reported clean accuracy (a 0.89-accurate model cannot flip on 0.79 of cases). Those prose numbers
carry the signature of the pre-parser-fix bug described in that file. This replication compares
against the per-record artifact, which is the internally consistent one. Flagged for the team;
not resolved here.
