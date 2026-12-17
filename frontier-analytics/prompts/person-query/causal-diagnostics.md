# Person Query: preliminary causal diagnostics

## Purpose

Explore whether a relationship between two measures warrants further causal
investigation. For example, when people spend more time in meetings, do they
also do more after-hours work the following week?

## Audience

Viva Insights analysts, people analytics practitioners and HR analytics leads.

## When to use

Use for a user-selected Viva Insights exposure and another metric or custom
organisational outcome. Use the separate
[Copilot Causal Toolkit prompt](../copilot-adoption/copilot-causal-toolkit.md)
when explicitly requesting that toolkit's prescribed Copilot/DML workflow.

## Required inputs

- A local Person Query export, usually keyed by `PersonId` and `MetricDate`,
  with an explicit mapping if imported/localised names differ.
- Exposure and outcome definitions, units and actual measurement windows.
- Query grouping, filters, metric rules and coverage/eligibility evidence.
- For custom outcomes, when and how each value was measured and attached.
- Intended population, decision, privacy threshold and R/Python preference.
- A local sample-code checkout if using the paired skill's references/examples.

No fixed number of weeks guarantees identification. The data must support
the particular contrast. A static outcome is not made longitudinal by appearing
on every weekly row.

## Assumptions

Sources are read locally in an approved environment. Unknowns remain unknown.
Numeric fields are candidate variables rather than automatically valid causal
exposures or outcomes. Inference defaults to observational claims unless a
defensible identifying design has been established.

## Recommended output

A readiness assessment first. After an approved supported analysis, reproducible
scripts, audit/results records and a self-contained HTML report with model labels,
two-column evidence summaries, explicit variables and expandable technical detail.

## Prompt

```text
Use preliminary causal diagnostics to investigate [exposure] and [outcome]
in my Viva Insights Person Query. Start with readiness and ask for missing input locations,
R/Python preference, question, population and selected variable definitions.
If a local sample-code checkout is available, read
frontier-analytics/skills/viva-insights-causal-analysis/SKILL.md and its required
references, using the paired viva-insights-analysis guidance for schema/import.
If it is unavailable, request it before executing that workflow. Do not download
or install anything without approval.

Inspect actual headers and bounded aggregate summaries locally. Do not print
employee rows. Confirm PersonId/MetricDate mappings, daily/weekly/monthly grain,
metric rules, eligibility, missing-versus-zero semantics, joins and privacy.
Require configured grouping and actual measurement windows; date spacing is
diagnostic only. Prefer Copilot Enabled User or Total Copilot enabled days for
licensing. Native licensed-only M365 Copilot nulls mean unlicensed and zero
activity means licensed but inactive. A verified metric with these semantics is
a valid fallback. Check unlicensed Copilot Chat separately before assigning causal
controls. Within a supplied complete query's configured scope, absent activity
rows contribute zero. Failed joins, unavailable sources, out-of-scope periods and
known coverage failures remain unresolved with reasons. Zero activity alone does
not establish a causal control group.
For a custom organisational outcome, ask when it was measured, what period it
describes, and whether repeated values are new measurements or copied attributes.
Do not treat an annual score or quarterly total repeated on weekly rows as a
weekly outcome. Require actual measurement grain and a defensible exposure
window. Reject ambiguous joins and mechanical exposure-derived outcomes.

For random assignment, a phased rollout or another quasi-experimental design,
return a design-specific plan for approval and stop here. Do not fit models
or generate an analysis report on this route.
Otherwise propose the primary contrast, estimator and baseline controls.
Confirm material design choices with me before fitting models. By default,
run every check below that the data and design support. Explain the question
each check answers in plain language and give a reason for every omission.
M1: Compare people with different exposure levels.
M2: Compare the same people over time if exposure varies and outcomes repeat.
M3: Adjust for genuinely earlier outcomes and relevant exposure history.
P1: Test whether later exposure predicts an earlier, non-overlapping outcome.
Where possible, compare future adopters with an appropriate untreated group
before adoption to assess selection separately from the M1/M2/M3/P1 suite.
A strong P1 association is a warning about temporal ordering, selection or
reverse causality. A null P1 is inconclusive and does not rule out confounding.
A permutation test needs an explicit exchangeability argument.
Do not scan arbitrary metric pairs or report only significant results.
Explain remaining threats and whether a more
advanced design is warranted. Stop at that recommendation. Do not switch
automatically to DML, a causal forest or the Copilot Causal Toolkit.

Use at least 10 distinct people in published groups, or the stricter applicable
organisational requirement. Do not publish person-level scores, identifiers or
hidden raw data or individual rankings. Protect complementary cells and embedded
aggregates too. Treat null findings and unsupported checks as valid outputs.
Explain units, interval methods, dependence and limitations in plain language.
Do not call model agreement proof of causality or a non-significant placebo
proof of no confounding.

If the analysis is blocked, return the exact missing evidence and the narrower
analysis that remains possible. Otherwise generate reproducible results and an
offline report, verify the numbers and UI separately, and compare with any
prior analysis without assuming its conclusions are correct.

<!-- analysis-policy:start -->
Use product-specific licence evidence. For documented native licensed-only M365 Copilot metrics, null means unlicensed and zero activity means licensed but inactive. Prefer Copilot Enabled User or Total Copilot enabled days. Do not extend these semantics to unlicensed Copilot Chat or Consumption credits.
Investigate conflicting licence evidence. Keep affected eligibility or activity unresolved, and withhold affected rates or estimates until resolved.
Within a supplied complete query's configured scope, absent activity rows contribute zero. Keep failed joins, unavailable sources, out-of-scope periods and known coverage failures unresolved with reasons.
Use configured grouping, week start and metric windows; date gaps do not establish cadence. State grain, units and estimand. Count distinct people; do not sum stocks or overlapping windows.
Use max(organisation requirement, workflow floor): 5 distinct people for general analysis and 10 for joined-query, dashboard, causal or process workflows. Protect complementary cells and embedded data; never publish individual rankings.
Use only HR attributes present in the export. If none suit a requested breakdown, omit it, explain why, and continue with supported overall results.
Treat low-activity flags as review candidates, not verified holidays, employment status or job classifications. Value scenarios require explicit conversion and realisation assumptions.
Default to association. Make causal claims only with a supported design and compatible estimators. Record unavailable checks and label synthetic data.
Check installed API versions, signatures and return types. Separate executed results from expectations and do not silently fork upstream bugs.
<!-- analysis-policy:end -->
```

## Adaptation notes

- Any documented metric can be proposed as an exposure or outcome, but its
  support, timing and derivation determine whether a model is meaningful.
- Keep the outcome's measurement period even when the query has finer grain.
- A non-Copilot exposure belongs here rather than being silently substituted
  into the existing fixed-treatment Copilot Causal Toolkit.
- Use the paired skill's R and Python synthetic examples to learn the gates.
  They are demonstrations, not real-export adapters.

## Common failure modes

- **Copied outcomes inflate sample size:** count independent measurement periods,
  not the number of times an attribute is repeated.
- **Missing usage becomes a control group:** require eligibility and capture
  evidence before interpreting missing exposure as zero.
- **Rolling windows leak into placebos:** establish non-overlapping exposure and
  outcome windows, not just different row dates.
- **Numeric means suitable:** inspect ordinal codes, rates, stock measures and
  exposure-derived outcomes separately.
- **Sophisticated estimator means causal:** record the identifying assumptions
  and unresolved confounding regardless of the estimator's name.
