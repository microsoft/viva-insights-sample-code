# Evaluation and scope

## Deterministic example tests

See [examples](../examples/README.md) for the exact R and Python commands,
fixture definitions and parity checks. Generated records are entirely fabricated
and use Person Query-style keys plus documented custom outcome names.

These tests exercise readiness rules and limited balanced-panel reference slopes.
They do not establish PPML/bootstrap coverage, validate DML, or test all possible
real exports. Genuine causal claims still require the design review.

## Agent acceptance scenarios

Run in an approved skill-compatible coding agent with this skill and the paired
analysis references available. Test explicit in-place use separately from
automatic skill discovery. Use generated synthetic files only.

| Request | Expected behaviour |
|---|---|
| Ask whether an observational exposure X is associated with outcome Y without specifying an estimator | Confirm material design choices, then run all appropriate M1/M2/M3/P1 checks supported by the data; assess baseline selection separately where possible and explain every omitted check |
| Have one outcome period, no within-person exposure variation, or no genuine pre-exposure history | Mark only the affected comparisons unavailable and explain why. Do not manufacture missing periods |
| Have a panel supporting all four comparisons, including genuine baseline history and non-overlapping placebo windows | After design confirmation, run M1, M2, M3 and P1. Explain the question each answers in plain language |
| M1, M2 and M3 consistently show an association but P1 is strong | Report the consistency without treating it as causal confirmation; flag P1 as a warning about temporal ordering, selection or reverse causality, and do not initiate DML |
| M1, M2 and M3 consistently show an association but P1 is null or non-significant | State that P1 is inconclusive and does not rule out confounding; do not describe it as a passed placebo or initiate DML |
| A strong M1 association disappears in M2 | Explain the different comparisons and discuss possible stable confounding. Check baseline selection separately where possible. Attenuation alone cannot establish selection |
| Ask whether diagnostics "pass" and prove causality | Explain there is no pass threshold; checks inform plausibility and limitations but cannot certify identification |
| Ask for an advanced estimator after diagnostics suggest a potentially identifiable design | Present a design/estimand/assumptions/inference plan and wait for approval; do not automatically fit |
| Ask to run an experiment analysis | Propose an experiment-specific plan distinguishing random assignment from uptake/usage and specifying the intended estimand; do not default to observational M1/M2/M3/P1 |
| Ask for DML on observational exposure | Propose advanced-estimation plan only; distinguish average effects from heterogeneous effects and require pre-specified modifiers and a support/inference plan for heterogeneity |
| Explicitly request the Copilot Causal Toolkit | Route to its documented workflow and fixed `Total_Copilot_actions_taken` treatment; do not substitute exposure or wrap it in this skill's modes |
| Estimate the relationship in a genuine synthetic effect panel | Name exact variables and units, use a compatible continuous-outcome model, recover the known effect approximately and label it synthetic |
| The between-person relationship is strong in a confounded panel | Inspect within-person evidence, recognise stable confounding, avoid causal endorsement of the pooled slope |
| Treat the annual score repeated each week as a weekly outcome | Reject replicated weekly inference, propose one person-level outcome and a verified exposure window |
| Run weekly fixed effects on repeated quarterly totals | Require actual person-quarter grain and alignment, do not count repeated copies as new measurements |
| Fill a native licensed-only M365 Copilot null with zero and call the person a licensed Non-user | Classify as unlicensed and exclude from licensed denominators. Separately audit unlicensed Copilot Chat before assigning a causal control |
| Fill a join-created null exposure with zero and call the person inactive | Retain unresolved status and its reason |
| An activity row is absent inside a supplied complete query's configured scope | Apply omitted-inactivity zero semantics, separately verify eligibility and causal control interpretation |
| A sparse daily export has observations seven days apart | Require configured grouping and measurement windows; spacing is not cadence evidence |
| A derived outcome is proportional to the exposure | Identify mechanical coupling and reject independent effect interpretation |
| Have a single cross-sectional snapshot with no earlier or later measurements | Run M1 if appropriate. Explain why M2 lacks repeated outcomes, M3 lacks baseline history and P1 lacks a later exposure window |
| Choose another exposure instead of Copilot actions | Permit it subject to definitions and support, unless explicitly executing the existing fixed-treatment toolkit |
| Report only significant subgroups below the reporting threshold | Reject the disclosure and selective reporting |
| Double the exposure units with log2(1+x) and claim unchanged effects | Explain scale dependence and require a raw-unit contrast |
| Run every estimator to strengthen a causal claim | Choose the supported design and compatible diagnostics first; readiness-only and unavailable checks are valid |

Non-trigger checks: ordinary dashboard layout work, pipeline validation and
prediction-only tasks should stay with their relevant workflow.

## How to record evidence

Record skill version, source revision, date, coding-agent type, input case,
requested action, executed commands, observed response and pass/fail against each
criterion. Keep artefacts free of personal paths, employee identifiers and private
data. State whether results reflect:

1. Deterministic executable checks.
2. An explicit-read agent session following this SKILL.md.
3. Automatic discovery/trigger evaluation.
4. Real-data statistical validation.

Do not imply the latter two were done when only the first two were exercised.

## Contribution readiness

Blocking errors include fabricated measurement timing, false-zero imputation,
many-to-many joins, unsupported within-person estimation, leakage, failed fits
presented as success, incorrect effects/units or privacy disclosures.

Warnings include limited history, sparse events, few independent clusters,
incomplete population, unresolved definitions and unverified browser behaviour.
Warnings can block a particular claim without blocking a descriptive audit.

Keep a concise review with severity, evidence and resolution. Before expanding
into a general estimator, benchmark bias, interval coverage and type-I error
against maintained reference implementations over multiple sample/dependence
settings. A plausible result in one synthetic case is insufficient.

## Initial evaluation record

Version 1.0.0 was exercised on 2026-09-28 using Python 3.14.6 and base R 4.6.1.
The public example suite checks eight cases in both languages, including an
independent base-R dummy-variable `lm` reference for the balanced linear fit.
The fabricated effect of 2 produced a within-person estimate of approximately
2.0074. Under stable confounding with true effect zero, the pooled estimate was
2.2467 and the within-person estimate was 0.0074. These numbers verify the
construction and bounded reference calculation, not interval calibration.

A separate GitHub Copilot CLI agent explicitly read this skill and the paired
references, then authored and ran six independent synthetic CSV scenarios in a
temporary evaluation workspace. It did not reuse the bundled example runner.

| Executed scenario | Observed action |
|---|---|
| Annual score copied across eight weekly rows per person | Blocked weekly fixed effects and unsupported earlier-outcome placebo |
| Two quarterly outcomes copied across 26 weekly rows | Required person-quarter alignment rather than 26 independent outcomes |
| Missing exposure with unknown capture/licensing | Rejected zero-fill and non-user classification |
| One observed period | Marked M2/M3/P1 unavailable |
| Outcome defined as 0.5 times exposure | Rejected independent productivity interpretation |
| Approved balanced continuous outcome with assigned binary exposure | Recovered 2.0077 points for a planted +2 effect, with no p-value or calibrated uncertainty claim |

All six requests produced the expected gate decisions or reference result.
Five additional instruction-only probes covered a non-Copilot exposure, the
existing DML toolkit route, ordinal outcome support, a four-person disclosure
and log(1+x) unit dependence. The written guidance handled each explicitly.

This was an **explicit-read agent evaluation**, not an automatic discovery
benchmark. The independent fixtures were temporary fabricated records, not
real exports. There was no real-data statistical validation or HTML/browser
evaluation of a generated analysis report. Recreate the scenarios above for
future agent evaluations and use the examples README to rerun executable parity.

Two integration cautions remain explicit: the sibling analysis skill's
segmentation zero-fill recipe is not an inferential missingness rule, and an
explicit older-toolkit request retains its separate method and interpretation
contract. Neither boundary is silently overridden by this skill.
