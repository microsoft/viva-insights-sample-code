# Choosing comparisons and inference

## Choose the analysis mode

For **preliminary causal diagnostics**, use the observational diagnostic suite below.
Record each comparison's population, timing and limitations. If exposure
and outcome overlap mechanically, redefine the contrast before proceeding.

For **advanced causal estimation**, propose the contrast, population, timing,
assignment mechanism, comparison group, identifying assumptions, baseline
controls, overlap, dependence, inference, sensitivity checks and implementation.
Identify blockers and seek approval before fitting. Choose by design and question:

| Question or design | What to propose |
|---|---|
| Randomised access | Estimate the effect of assignment. Account for noncompliance and the unit of randomisation. |
| Phased rollout or policy change | Check rollout timing, comparison groups, anticipation and pre-trends before proposing an event study or difference-in-differences. |
| Average effect with plausible adjustment for measured confounders | Consider double machine learning (DML), for example LinearDML if the effect model fits the contrast. Specify how cross-fitting keeps dependent observations together. |
| How effects vary by baseline characteristics | Consider CausalForestDML only with credible adjustment and enough comparable observations across exposure levels within subgroups. Pre-specify modifiers and address uncertainty, multiplicity and validation of exploratory findings. |

If important confounders are missing or exposure groups lack overlap, explain
what data or design would help. A larger sample, a null placebo or agreement
across models cannot resolve these problems.

## Define the contrast

State the exposure change, outcome window and target population in one sentence.
For example, a ten-action increase and subsequent measured collaboration hours,
or mean exposure before a survey wave and its score. Custom organisational
outcomes may be binary, ordinal or continuous. Do not default to count models
because the source is a Person Query.

Separate treatment assignment (such as licence rollout) from subsequent chosen
usage. Randomised access does not make observed usage random. Draw a simple
causal ordering or diagram to select baseline controls and avoid adjusting for
mediators, post-exposure selection or outcome components.

Network sizes and similar stocks can repeat across the weekly rows of a month.
Their dates identify snapshots rather than the dates of the interactions they
count, and a boundary-month value can include contacts from outside the selected
weeks. Before treating a snapshot as a later outcome, or an earlier one as a
baseline, verify that its measurement window does not overlap the exposure
period. Averaging repeated values fixes aggregation but does not establish
temporal order. See the variable suitability table in the
[Person Query contract](person-query-contract.md).

## Observational diagnostic suite

After the analyst confirms the design, run every comparison the data and
design support by default. Explain each omission. No check has to pass before
another can run. For readiness-only requests, assess feasibility without fitting.

Adapt these questions to the analyst's measures and time windows:

| Check | Example: Copilot usage and after-hours work | Required support and caveat |
|---|---|---|
| M1: Between-person | Do people who use Copilot more tend to spend less time working after hours? | Exposure varies across people. Justify the population and adjustments. Stable and changing confounders can affect the comparison. |
| M2: Within-person | In weeks when someone uses Copilot more than usual, do they spend less time working after hours than usual? | Outcomes are measured repeatedly and exposure varies within people. Time-varying confounding remains possible. |
| M3: Prior-outcome adjustment | Does the association persist after accounting for previous after-hours work and relevant Copilot usage history? | Use genuine baseline measurements and no future information. Adjusting for history may change the estimand. |
| P1: Timing placebo | Does future Copilot usage also predict earlier after-hours work? | Use justified, non-overlapping windows. Investigate persistence, anticipation and reverse causality. |

Use exact model-specific fields and samples. Calendar fixed effects remove
common additive shocks in a linear model, not every seasonal or organisational
difference. A static outcome repeated across rows is not suitable for M2.
Lagged outcomes in short fixed-effects panels can introduce dynamic panel bias.
Even if M1 to M3 agree, a strong P1 association raises doubts about the
direction of the relationship. It cannot establish reverse causality on its own.

Fixed effects do not diagnose stable selection they difference out. Baseline
comparisons of future adopters and appropriate untreated units can address that
question more directly. A timing placebo that is not significant does not
establish no selection, especially with low power.

Joint lead/current/lag terms and separate marginal regressions answer different
questions. Document the choice, inspect autocorrelation/collinearity and do not
infer reverse causality solely from an unstable sign in a joint model.

## Estimators and adjustment

- Continuous outcomes: a justified linear or nonlinear mean model. Inspect
  support, influence and dependence. Numeric rating codes are not automatically
  interval scales.
- Non-negative counts or amounts: PPML may be appropriate for a multiplicative
  conditional mean. Integer support and equal mean/variance are not required for
  PPML consistency with a correctly specified mean. Inspect separation, convergence
  and all-zero/dropped units.
- Binary outcomes: logit/risk models with interpretable contrasts. An odds ratio
  is not a probability ratio. Check separation and sparse events.
- Rates/proportions: verify numerator/denominator and justified offset or binomial
  formulation. Zero denominators are not zero outcomes.
- Ordinal, censored or time-to-event outcomes: propose a suitable specialist
  model or limit the analysis. Do not force the balanced OLS example onto them.

For real data, check existing package functions and maintained estimators.
Record package versions and verify arguments before use. The examples only
demonstrate balanced two-way demeaning and OLS on specified synthetic cases.
They are not an unbalanced-panel estimator or a production inference library.

Cluster or otherwise account for dependence at the relevant unit/assignment
level. A large number of weekly rows does not compensate for few people or
teams. Few-cluster bootstrap methods are estimator- and design-specific. Verify
implementation, null restrictions and applicability rather than copying a custom
bootstrap from another project. Report the interval and p-value methods separately.

Check cluster support before fitting. Count the clusters in each model sample
and their sizes, and look for a dominant cluster or high-leverage units. When
too few clusters remain, say that clustered inference is unavailable and name
the assumption behind any interval reported instead. Independent-person
intervals such as HC3 do not address team or organisation dependence, so do not
present them under a clustered-inference claim.

Name the effective controls, meaning the terms that still vary in the fitted
sample. Pooling rare categories can leave a tiny remainder or make an attribute
constant, and a constant attribute contributes no adjustment even when it is
listed in the specification. Keep pooling and modelling thresholds separate
from the privacy minimum for publication. Attributes assigned from the first
observed in-window value are not verified pre-exposure controls.

## Credibility checks

Predeclare the primary outcome/model, then choose diagnostics with an explicit
null, scope and interpretation:

- Scale and functional-form alternatives, with original-unit contrasts.
- Influence of extreme observations or units, without selective removal.
- Alternative samples and documented missingness assumptions.
- Timing placebos or negative-control outcomes with defensible causal meaning.
- Permutations only when exchangeability or the assignment scheme supports them.
  Preserve dependence, blocks and time structure as necessary.

A Monte Carlo permutation p-value includes ties and uses
`(extreme_draws + 1) / (draws + 1)`. A random seed makes it reproducible, not valid.
If exposure reshuffling destroys confounding or serial structure, do not call it
calibrated causal inference. Mark it unavailable or explicitly heuristic.

An OLS change statistic and a within-person PPML coefficient may use different
weights, samples, scales and estimands. Agreement is not independent confirmation,
and disagreement is not automatically a failed model.

Do not scan arbitrary exposure/outcome/subgroup combinations and report only
significant ones. Label exploration, preserve null findings and address
multiplicity or validation on independent data.

## Scale integrity

`LogExposure = log2(1 + Exposure)` changes by one when **1 + Exposure** doubles.
It is only approximately per doubling of exposure at larger positive values.
For a raw-unit change x0 -> x1:

`delta = log2((1 + x1) / (1 + x0))`

- Linear outcome model: `outcome difference = beta * delta`.
- Log-link mean model: `mean ratio = exp(beta * delta)`.
- Logit model: `odds ratio = exp(beta * delta)`.

Multiplying exposure by ten changes `log2(1 + Exposure)` nonlinearly near zero.
Do not claim invariance to unit conversion. A log-transformed outcome also
requires explicit retransformation assumptions and original-scale interpretation.

## Coexistence with other repository methods

The Copilot Causal Toolkit is a separate DML workflow with a prescribed
`Total_Copilot_actions_taken` treatment and its own notebooks and helpers.
The workbench does not replace, edit or automatically wrap those helpers.
Inspect the selected notebook's actual grain, preprocessing, controls, estimand
and inference before combining results or claiming methodological equivalence.

The existing methodology materials describe both longitudinal residualisation
and person-level aggregation. Resolve that distinction against the executed
notebook rather than assuming all toolkit estimates are within-person.
DML, cross-fitting and sensitivity statistics do not remove the need for
unconfoundedness, overlap and valid control timing. Do not inherit universal
E-value cut-offs or claim that adding more contemporaneous metrics guarantees
confounder control.

Difference-in-differences, event studies, instruments and discontinuities need
their own design-specific review. V1 returns a proposed plan for those requests.
Existing examples are resources to inspect, not automatic evidence of validity.
For choosing among these designs under staggered, function-led rollouts, see the
[causal decision guide](https://microsoft.github.io/viva-insights-sample-code/articles/causal-questions-ai-usage/).
Staggered-robust event-study examples are available in
[R](https://github.com/microsoft/viva-insights-sample-code/blob/main/examples/utility-r/event-study-did.Rmd)
and [Python](https://github.com/microsoft/viva-insights-sample-code/blob/main/examples/utility-python/event-study-did.py).

## Claim language

Default to association for observational exposure. State effect size, precision,
identification and provenance separately. Do not equate a p-value with the
probability of no effect, or a non-significant estimate with equivalence.
More external collaboration is not necessarily more sales, and less after-hours
activity is not a measured reduction in burnout.

Reports must be accessible as well as technically complete. Follow
[Reporting and verification](report-and-verification.md): use semantic headings
and tables, keyboard-operable interactions, accessible names/descriptions and
visible explanations; do not convey meaning through colour or hover-only text.
