# Copilot demo reports

Three self-contained R Markdown dashboards demonstrate different analysis questions.
All data used by these demos are generated synthetic data. No report establishes
causal effects, wellbeing or overall productivity from tool activity.

Use [Joining Viva Insights queries](https://microsoft.github.io/viva-insights-sample-code/query-join-guide/)
for query setup, export schemas and person-week integration. This page covers the
templates' specific inputs, synthetic assumptions and rendering commands.
The general tutorial does not extend the real runner's supported inputs.

| Report | Source | Rendered report | Scope |
|---|---|---|---|
| Copilot Consumption and Ways of Working | [Rmd](copilot-consumption-ways-of-working-simulation.Rmd) | [HTML](copilot-consumption-ways-of-working-simulation.html) | Copilot credit consumption alongside collaboration patterns, by service, organisation and function, including credit concentration and heavy-user consumption patterns. |
| Developer Experience and Copilot | [Rmd](github-copilot-developer-productivity-simulation.Rmd) | [HTML](github-copilot-developer-productivity-simulation.html) | Baseline working conditions for the developer population organised around GitHub Copilot usage: a heavy GitHub-use group defined and profiled on the Overview, collaboration, focus, after-hours and network breadth each compared across the three GitHub-intensity groups, plus feature/model/language breakdowns, GitHub coverage, M365 Copilot credit consumption and an evaluation framework. |
| AI Usage Dashboard | [Rmd](ai-usage-dashboard.Rmd) | [HTML](ai-usage-dashboard.html) | Cross-service observed AI reach, usage per person per week, rollout trends, separate credit rates, group comparisons and collaboration activity by credit level. |

## AI Usage Dashboard

This dashboard answers five questions: who is using AI, what they use, how much
they use, whether usage changes over time, and how groups differ. It combines
M365 Copilot, Cowork, agents, metered M365 services and GitHub Copilot. The time
selector offers the latest four or eight weeks and the full thirteen-week product
window, shown by default. The group selector compares organisations, functions or teams using each
person's latest attributes in that window.

Render from the repository root:

```powershell
Rscript examples/utility-r/render-ai-usage-dashboard.R
```

Keep [ai-usage-dashboard-helpers.R](ai-usage-dashboard-helpers.R),
[ai-usage-dashboard-simulation.R](ai-usage-dashboard-simulation.R),
[copilot-super-panel-helpers.R](copilot-super-panel-helpers.R), the R Markdown
source and `_data/` in their repository layout. Dependencies are `dplyr`, `tidyr`,
`jsonlite`, `knitr`, `rmarkdown` and Pandoc. The dedicated renderer knits the
source and produces a lightweight standalone HTML page without flexdashboard,
CDN libraries, external assets or runtime data requests. An optional first
argument selects another HTML output path.

The minimum group size defaults to 10 people. To match an organisation's Viva
Insights minimum group size, pass a whole number of at least 5, for example
`Rscript examples/utility-r/render-ai-usage-dashboard.R --minimum=5`. The
`minimum` parameter in the R Markdown header does the same when knitting from
RStudio or `rmarkdown::render()`. Values below 5 are rejected. A lower minimum
shows more small groups, but it also makes it easier to infer information about
individuals by comparing related figures, so agree the setting with your privacy
reviewers.

The renderer applies a seeded rollout scenario to the eight raw synthetic exports
in memory, before the shared person-week aggregation. Staggered team activation,
weekly participation, changing demand and a temporary dip with recovery produce
an illustrative adoption story rather than a forecast. Licences, HR attributes
and deliberate missing-value masks are preserved. GitHub feature allocations
reconcile to accepted completions and chat requests; credit records follow
billable activity. Agent returning indicators are recomputed from the scenario,
which assumes no agent use before its first week. No committed CSV or other
demo's input is rewritten. To analyse the baseline fixtures without the scenario,
call `read_business_leaders_data(data_dir)` without `scenario = TRUE`.

**Interpretation:** overall AI reach is a distinct-person union of positive
activity, not the sum of product user counts. Known processing gaps remain
unresolved. Counts are labelled as lower bounds where necessary, and full
M365 adoption is unavailable when licensed activity is incomplete or when
licence or activity counts are withheld for disclosure protection. Native
licensed-only M365 null semantics do not turn deliberately missing synthetic
activity into a licence signal. GitHub row presence is not provisioning.
Incomplete activity rates are labelled as lower bounds. GitHub acceptance is
calculated over received observations and may change with complete coverage.

**Intensity denominator:** recorded activity divided by all roster person-weeks,
including non-users, unlicensed people and person-weeks with activity gaps.
Group rates use the group's full roster; service, agent and feature rates use
the whole organisation. These are recorded lower bounds where coverage is
incomplete, not imputed usage. Raw totals are retained only in expandable audit
details. Acceptance and returning-user shares keep their specialised denominators.

**Collaboration activity:** the Person Query supplies emails sent, Teams chats
sent, meetings attended and collaboration hours. Compare one measure at a time
across no-recorded-credit and low/medium/high positive-credit groups, or inspect
aligned weekly rates for the entire roster or an organisation, function or team.
The low/medium/high cutoffs are positive-credit terciles for the entire roster
in the selected period; ties stay together, so a group can be empty. Filters
retain those cutoffs and use each person's latest group in the selected window.
Both credit and activity rates use all group person-weeks. Missing activity is
not imputed: partial observations produce labelled recorded lower bounds, while
all-missing outcomes are unavailable. Incomplete credit observations withhold
that product's credit-group comparison. No recorded credits do not establish
non-use of AI. The scenario does not manufacture a relationship, and differences
may reflect roles, teams or other work patterns rather than an AI effect.

Credit units are not pooled or converted into currency. Satisfaction, completion
outcomes, forecasts, monetary costs and unlicensed Copilot Chat are not supplied.
Out-of-roster agent users are excluded and flagged without exposing small counts.
Some aggregates are withheld under the dashboard's small-group and complementary
suppression rules before data is embedded in the HTML. These rules do not prevent
inference by comparing overlapping windows, credit bands, teams or other linked
aggregates. This is a synthetic demonstration, not an approved real-export adapter
or a privacy guarantee. Real use requires an organisation-specific disclosure
review and suitable controls.

## Which queries each report needs

All three synthetic reports draw on Person, Consumption and GitHub fixtures, but they
do not need the same files. This table describes demo inputs, rather than the
narrower real-v1 adapter. Only Business Leaders uses the current Agent exports.

| Export | Query | Consumption | Developer Experience | Business Leaders |
|---|---|---|---|---|
| `PersonQuery.csv` | Person | Required | Required | Required |
| `PeopleMetaData.csv` | Consumption | Required | Required | Required |
| `PersonM365CreditsMetrics.csv` | Consumption | Required | Required | Required |
| `PersonGitHubCreditsMetrics.csv` | Consumption | Required | Required | Required |
| `PersonGitHubActivityMetrics.csv` | GitHub | Required | Required | Required |
| `GitHubActivityBreakdownByFeatureMetrics.csv` | GitHub | Not used | Required | Required |
| Other three GitHub breakdowns | GitHub | Not used | Required | Not used |
| `AgentMetadata.csv` and `PersonAgentActivityMetrics.csv` | Agent | Not used | Not used | Required |

The Consumption report reads **five exports**; the Developer Experience report reads
all **nine**. `build_copilot_super_panel()` takes `include_github_breakdowns = FALSE`
for the five-export path, and the consumption report uses it. Opting out removes only
the feature, language and model drilldown columns — every measure that remains in the
panel is identical either way.
Business Leaders reads **eight** exports, adding the feature and two Agent files
to the five-export panel without joining dimensional rows into that panel.

The Consumption report needs the GitHub *activity* file even though it presents no
feature or model drilldowns, because that file carries explicit weekday zero rows.
Those zeros are what separate "observed with no GitHub use" from "not observed" in the
product usage mix. The sparse GitHub credit file cannot make that distinction on its
own: it records billable days only, so a developer who was observed but never
generated billable usage has no credit row at all.

## Reading consumption intensity

The Consumption report separates **how much** a person consumes from **how
consistently** they consume it. Credit concentration reports the share of each
product's observed credits used by its highest-volume people, ranked within
that product; M365 and GitHub credits are never pooled into a shared
denominator. The heavy-user pattern split then divides heavy users into
sustained and intermittent consumers.

Every threshold is a parameter declared in the report setup
(`CONCENTRATION_CUTS`, `HEAVY_USER_SHARE`, `HIGH_WEEK_PERCENTILE`,
`SUSTAINED_WEEK_SHARE`) and the published rule text is generated from those
constants, so a threshold change cannot leave a stale rule on the page.
Narrower heavy-user cuts are permitted and are withheld automatically whenever
a resulting group falls below the publication floor — the highest-volume people
are also the fewest. Consistency is measured inside the 13-week product window
only: it is a lookback description, not a trend, and unobserved weeks are
excluded from both the threshold and the per-person counts.

## Navigating Developer Experience
GitHub Copilot usage is the organising lens of the whole report. Start with
**Overview**, which defines the **heavy GitHub-use** group and shows where it
concentrates by team and role where disclosure permits, then explore **Collaboration**, **Focus**,
**After-hours** and **Network**. The **More** menu holds GitHub
feature/model/language breakdowns, GitHub coverage, working-pattern comparisons
and methods. The overview's pillar cards are links; exact values, composition
and longer definitions expand in place.

**Heavy GitHub use is defined on the GitHub-observed population.** Heavy users
have accepted code completions plus user-initiated chat requests at or above
the 80th percentile among GitHub-observed developers with recorded use over
the baseline. These interaction types are not equivalent units of value.
All ties at the threshold are included, so more than 20% can qualify, including
all recorded users when volumes are equal. The published rule text is generated from the
`HEAVY_GITHUB_SHARE` constant, so a threshold change cannot leave a stale rule
on the page. The headline share is always reported against the GitHub-observed
denominator — heavy users are 13.8% of the 268 observed developers in this fixture,
not a share of just the 184 with recorded use. The three groups
(**Heavy GitHub use**, **Other recorded use**, **No recorded use**) partition the
observed population and are gated by the same disclosure helpers as every other
split: if any positive group or the unobserved complement falls below the floor,
the whole partition, counts in prose, and comparisons are withheld.
Heavy team and role breakdowns additionally require the joint Team x Role x
intensity cells, including unresolved observation, to meet the floor. This
conservative gate withholds those breakdowns in the supplied fixture even though
the overall three-group comparison is publishable. Each pillar retains a
confounding note: comparisons may reflect team or role composition rather than
an effect of the tool.

**Each pillar leads with the three-group GitHub-intensity comparison** and keeps
the team view where it still adds value. The comparisons are unadjusted and
descriptive; no causal or productivity claim is implied.

**Collaboration and Network cover both load and breadth.** Collaboration,
meeting, email, chat and call hours describe how much coordination happens and
through which channels. Network measures — internal and external network size,
strong ties, diverse ties and network outside the organisation — describe how
many distinct people that coordination reaches, and have their own top-level
page. These count people rather than hours, and Viva Insights derives them over
a trailing window, so they are standing levels rather than weekly flows: they
are never summed across weeks and should not be read as week-on-week movement.
A larger network is not inherently better. The Network page and the
working-patterns page repeat the comparison across GitHub-intensity groups,
where the differences remain unadjusted and descriptive.

The report uses embedded SVG charts, a reflowing small-multiple grid and separate
wide-chart renders for desktop, tablet and mobile. Long tables show ten rows first
with an expandable remainder; on phones, column labels stay beside each value.
These presentation changes do not equate missing observation with zero or weaken
the privacy floor. "Recorded GitHub use" is a subset of developers with complete
GitHub activity observation, not another name for that observed population.

## Synthetic fixtures and their schema

The `_data/` folder contains **fully synthetic values in dated export-shaped
schemas**. Its Consumption layout and metadata differ from the current join
guide, so matching fixture headers does not establish compatibility with a
current download. Earlier versions also carried token counts, a task-type
breakdown, an eligibility/coverage reference file and an M365 actions feed with
no corresponding query. Those invented fields were removed.

The current [join tutorial](https://microsoft.github.io/viva-insights-sample-code/query-join-guide/)
takes precedence for real cross-query integration. The single
deterministic generator is [simulate-query-exports.R](simulate-query-exports.R), and
[_data/README.md](_data/README.md) is the authoritative manifest for the committed
fixtures' keys, fields, grains and synthetic assumptions.

```
_data/
  person-query/
    PersonQuery.csv
  consumption-query/
    PeopleMetaData.csv
    PersonM365CreditsMetrics.csv
    PersonGitHubCreditsMetrics.csv
  github-query/
    PersonGitHubActivityMetrics.csv
    GitHubActivityBreakdownByFeatureMetrics.csv
    GitHubActivityBreakdownByLanguageFeatureMetrics.csv
    GitHubActivityBreakdownByLanguageModelMetrics.csv
    GitHubActivityBreakdownByModelFeatureMetrics.csv
```

One folder per query, mirroring an unpacked download. All three outputs describe one
shared population, so cross-query joins are meaningful exactly as they would be in a real
tenant. The CSVs are ordinary readable files with no zip dependency. The generated HTML
embeds its charts, styles and scripts, and embeds no person identifiers or local paths.

### CodeQL scope for generated reports

Self-contained reports embed copies of third-party JavaScript. The
[CodeQL configuration](../../.github/codeql/codeql-config.yml) lists specific
rendered files to avoid repeating findings across copies of the same libraries.
It leaves new HTML files in scope by default. Review bundled dependencies when
updating the reports. Excluding an output does not fix its dependencies.

Keep authored JavaScript in standalone source files. For example, the Developer
Experience report embeds [its navigation script](github-copilot-developer-productivity-navigation.js)
when rendered, so the report still works offline and CodeQL can analyse the source.

**Maintainers:** Merging this file alone does not activate it. For GitHub default
setup, check the [repository property](https://docs.github.com/code-security/concepts/code-scanning/repository-properties)
`github-codeql-config-file` with a repository administrator. It should reference
`.github/codeql/codeql-config.yml`. Check for an organisation-managed configuration
before making changes. After the next successful JavaScript analysis on `main`,
verify that the run used this configuration and review the results against
[issue #18](https://github.com/microsoft/viva-insights-sample-code/issues/18).

### Regenerate the reports

Regenerate everything with:

```powershell
cd examples/utility-r
Rscript simulate-query-exports.R
```

The generator is seeded and validates the whole ordered schema bundle and synthetic
allocation invariants before writing.
It fails rather than exporting a broken file.

### Fixture-specific assumptions

For historical-person keys, spending-policy grain, raw headers and conditional
daily-to-weekly aggregation, follow the
[join tutorial](https://microsoft.github.io/viva-insights-sample-code/query-join-guide/).
The assumptions below explain these particular fixtures. The helper's daily
coverage logic is not automatically compatible with weekly exports just because
the general tutorial supports them.

- **Empty policy/limit cells need a verified interpretation.** This recipe uses empty
  values alongside an all-zero policy ID for no policy; a real empty value alone
  does not establish absence of policy.
- **The GitHub activity file contains explicit zero rows.** A zero row is observed
  inactivity; a missing row has unknown status, not proof of no provisioning.
- **`PersonGitHubCreditsMetrics` is sparse, but `PersonGitHubActivityMetrics` is not.**
  The credit file carries a row only where billable usage occurred, so activity coverage
  and credit coverage are two different questions. Requiring five credit rows a week to
  accept an activity week discards every fully observed but partly inactive week — in
  these fixtures that was 89% of them. Resolve credit coverage on its own terms: the
  set of credit dates must equal the set of observed billable dates, and a week with
  no billable day is a measured zero. Compare the dates rather than their counts — a
  missing credit date offset by a spurious one leaves the counts equal.
- **Category membership in the breakdown files is persistent, not per-day noise.**
  Developers keep stable languages, models and surfaces, so cohorts share the same
  breakdown cells. A simulation that re-rolls those categories each day gives almost
  everybody a unique membership signature, and a linked cross-tab family built on that
  can never be published under a group-size floor.
- **In this simulation only, the four breakdowns are margins of one allocation.**
  Equality with activity and completion-model attribution are illustrative synthetic
  invariants, not verified real-export semantics. Confirmed headers alone never justify
  enforcing equality. The daily two-dimensional exports have no `Share` column.
- **Product history is shorter than collaboration history.** Here the person query covers 26
  weeks and the product feeds the final 13. Do not assume the windows align.

## Deriving eligibility and coverage

No Viva Insights query produces an eligibility or coverage file, so these signals must be
kept separate by evidence class:

| Question | Real signal |
|---|---|
| M365 eligible in this week? | `Total_Copilot_enabled_days > 0`; static `IsCopilotLicensed` is context, not an override for zero-enabled weeks |
| Provisioned for GitHub Copilot? | Independent provisioning evidence; a row establishes observation only and an absent row remains unknown |
| Was this GitHub week observed? | The weekday activity rows, including their measured zeros — not the sparse credit rows |
| Are this week's GitHub credits resolved? | The credit dates match the observed billable dates exactly, with no missing and no unexpected date; a week with no billable day resolves to a measured zero |
| Used Copilot on this day? | A row with a non-zero measure, not the absence of a row |

Fill an absent activity record with zero **only** when eligibility is independently
established. Against a real export you also need evidence of ingestion completeness and
expected coverage before absence can be read as non-use. A sparse export does not by itself
prove non-use. M365 completeness is unknown by default in the helper; no filename or
schema match certifies it. Consumption missing person-weeks remain unknown; recorded
sums divided by analysis weeks are lower bounds, not verified complete-period totals.

M365 Copilot credits and GitHub AI credits remain separate units. No common-unit
conversion, combined total or cross-product share is established.

## Privacy

Every published group requires at least 10 distinct people by default. Business Leaders
can lower this to match an organisation's Viva Insights minimum group size, but never below 5.
A composition breakdown with any
cell below the minimum is withheld with all linked margins. Positive contributors, overlapping
membership patterns and complements also meet the floor. These rules do not stop every
inference from comparing related figures, such as overlapping time windows in Business
Leaders. Charts contain aggregates rather than
individual points. Identifiers in `_data/` are synthetic GUIDs that exist only to demonstrate
joins.

Do not put customer exports in this sample repository or in shareable HTML.

## Rerun

Knit either Rmd in RStudio, or from `examples/utility-r`:

```powershell
Rscript render-github-developer-experience.R
Rscript -e "rmarkdown::render('copilot-consumption-ways-of-working-simulation.Rmd')"
```

The render script also works when passed by full path from another working directory.
It checks existing packages and Pandoc, renders the HTML and prints data-validation results.
If Pandoc is not found, set `RSTUDIO_PANDOC` to its installed folder before running the script.
The script does not install packages.

The developer report sources
[github-developer-experience-helpers.R](github-developer-experience-helpers.R), which reads
the committed CSVs and performs derivation, validation, aggregation and presentation. It no
longer generates data; that responsibility belongs to `simulate-query-exports.R`.

Dependencies: R, Pandoc, `rmarkdown`, `flexdashboard`, `knitr`, `dplyr`, `tidyr`,
`ggplot2`, `scales`, `stringr`, `htmltools` and `vivainsights`. The developer report's
SVG device also needs Cairo graphics support (`capabilities("cairo")` in R).
Runtime package versions appear in each report's methods.

After rendering Developer Experience, its responsive layout and navigation can be
checked with the same Playwright and system Edge setup used for report screenshots:

```powershell
node scripts\check-developer-report-layout.js
node scripts\capture-report-screenshots.js --github-only
```

Run these from the repository root. The layout check covers all nine pages at
desktop, tablet and phone widths, including expanded content and keyboard controls.
Pass an output directory to the layout script to retain screenshots.

## Adapting to real data

Never replace committed fixtures with customer files. Use a separate approved workspace.
The supplied real v1 runner is credits-only; sessions, Person Query associations and
GitHub panels need separately implemented and verified adapters. Matching fixture headers
is not a like-for-like real build or semantic certification. The credits-only
adapter uses Consumption activity and matching people metadata without requiring
a Person Query. For a separately implemented cross-query adaptation, follow the
[join tutorial](https://microsoft.github.io/viva-insights-sample-code/query-join-guide/);
its combined panel is not a drop-in input to the existing runner.
`vivainsights::import_query()` can import supported flexible queries.

## Research and measurement gaps

- [SPACE](https://queue.acm.org/detail.cfm?id=3454124): multidimensional productivity across
  satisfaction and wellbeing, performance, activity, communication and collaboration, efficiency and flow.
- [DevEx](https://queue.acm.org/detail.cfm?id=3595878): feedback loops, cognitive load and flow,
  combining developer feedback with system measures.
- [DORA](https://dora.dev/guides/dora-metrics/): current five-metric delivery framework at the
  application or service level, covering throughput and instability.
- [Viva Insights metric definitions](https://learn.microsoft.com/en-us/viva/insights/advanced/reference/metrics):
  primary source for paraphrased meeting, focus and after-hours definitions.

Survey, pull-request, delivery and service-quality outcomes are absent. No outcome fields were
fabricated to complete the framework. Calendar availability does not measure coding or
psychological flow. After-hours collaboration does not measure total work time and does not
diagnose burnout. Credit consumption measures resource use, not the quality or value of the
output.

**Next step for real use:** the manager, analyst and delivery owner should agree the workflow
question, measurement owners, comparison design and success criteria before running a pilot.
Synthetic values require no operational response.
