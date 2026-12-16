# Prompt Card Library

This directory contains **prompt cards**, ready-to-use prompts that you can paste directly into a coding agent (such as [GitHub Copilot](https://github.com/features/copilot), [Claude Code](https://docs.anthropic.com/en/docs/agents-and-tools/claude-code/overview), or similar tools) to generate analytics outputs from Viva Insights data.

## What is a prompt card?

A prompt card is a structured document that contains:

- **Purpose**: What the output is designed to answer
- **Audience**: Who the output is for
- **When to use**: The scenario that triggers this analysis
- **Required inputs**: The data you need before running
- **Assumptions**: What the prompt expects about your data
- **Recommended output**: The format of the deliverable
- **Prompt**: The full text you paste into your coding agent
- **Adaptation notes**: How to customize for your environment
- **Common failure modes**: Known pitfalls and how to avoid them

## How to use a prompt card

1. **Prepare your data.** Export the required query from the Viva Insights Analyst portal (or Purview audit logs, depending on the card).
2. **Open your coding agent.** Launch GitHub Copilot, Claude Code, or your preferred AI assistant in a workspace that has access to R or Python.
3. **Copy the prompt.** Navigate to the relevant prompt card below and copy the full text from the **Prompt** section.
4. **Paste and run.** Paste the prompt into the agent. Point it at your data file when asked (or prepend the file path to the prompt).
5. **Review and adapt.** Check the output against the **Common failure modes** section. Use the **Adaptation notes** to customize.

> **Tip:** You can prepend context to any prompt. For example: _"My CSV is at `./data/person-query.csv`. The Organization column is called `Org`."_ followed by the full prompt text.

## Available prompts

### Copilot Adoption

| Prompt Card | Description |
|---|---|
| [Dashboard Overview](copilot-adoption/dashboard-overview.md) | Generate a comprehensive static HTML dashboard showing Copilot adoption trends, usage patterns, and organizational breakdowns. |
| [AI Adoption Across Tools](copilot-adoption/ai-adoption-overview.md) | Describe observed AI reach, high-usage cohorts and group differences using Person, Consumption and Agent queries. |
| [Executive Summary](copilot-adoption/executive-summary.md) | Produce a concise executive memo summarizing Copilot adoption metrics, key findings, and recommendations for VP/C-suite audiences. |
| [Segmentation & Churn](copilot-adoption/segmentation-and-churn.md) | Classify users into usage segments, track segment transitions over time, and calculate churn rates. |
| [ROI Estimation](copilot-adoption/roi-estimation.md) | Estimate return on investment for Copilot by quantifying time savings, productivity value, and license cost breakdowns. |
| [Executive PowerPoint Deck](copilot-adoption/executive-powerpoint-deck.md) | Generate an exec-ready 10-15 page PowerPoint deck with editable native charts. |
| [Copilot Causal Toolkit](copilot-adoption/copilot-causal-toolkit.md) | Run a causal inference analysis using the Copilot Causal Toolkit, then interpret results for senior leadership. Two prompts: one to run the analysis, one to interpret outputs. |

### Person Query analysis

| Prompt Card | Description |
|---|---|
| [Employee Wellbeing and Workload Signals](person-query/employee-wellbeing.md) | Review elevated collaboration and connected-time exposure, group differences and exploratory associations without diagnosing burnout. |
| [External Collaboration Patterns](person-query/external-collaboration.md) | Report participation, intensity and functional trends, with external counterpart views only when suitable data are supplied. |
| [Preliminary causal diagnostics](person-query/causal-diagnostics.md) | Investigate two measures with the supported M1/M2/M3/P1 checks. Assess selection and decide whether further causal analysis is warranted. For the fixed Copilot usage workflow, see the [Copilot Causal Toolkit](copilot-adoption/copilot-causal-toolkit.md). |

### Query dashboards

Use these R-first journeys to reuse the reference implementations rather than
generate a new dashboard from scratch.

| Prompt Card | Description |
|---|---|
| [Consumption Dashboard](copilot-dashboards/consumption-dashboard.md) | Reproduce the synthetic demo or build a credits-only report from documented exports. |
| [Developer Experience Dashboard](copilot-dashboards/developer-experience-dashboard.md) | Reproduce/customise the demo or assess real GitHub input readiness; no verified real adapter in v1. |

### Purview Augmentation

| Prompt Card | Description |
|---|---|
| [Agent Usage Analysis](purview-augmentation/agent-usage-analysis.md) | Analyze Copilot agent and extension usage patterns from Purview audit logs. |
| [Audit Log Parsing](purview-augmentation/audit-log-parsing.md) | Parse and clean raw Purview audit log exports into analysis-ready flat tables. |

## Tips for adapting prompts

- **Column names vary between tenants.** Always verify your actual column names against what the prompt expects. Prepend a note like _"In my data, the Organization column is called `Org`."_
- **Granularity matters.** Most prompts assume person-week data. If your export is person-day, instruct the agent to aggregate first.
- **Privacy thresholds.** Always use max(organisation requirement, workflow floor):
  generic 5, joined-query/dashboard/causal 10 distinct people. Protect
  complementary cells and embedded data; no individual rankings.
- **Language preference.** Prompts default to Python. If you prefer R, add _"Use R instead of Python"_ before the prompt.
- **Package availability.** Prompts reference the [vivainsights R package](https://microsoft.github.io/vivainsights/) and [vivainsights Python package](https://microsoft.github.io/vivainsights-py/). Install them beforehand if you want the agent to use them.

The [shared analysis policy](../skills/viva-insights-analysis/reference/analysis-policy.md)
and [workflow support table](../skills/viva-insights-analysis/reference/workflow-support.md)
own common guidance. Copyable prompts include the rules needed offline.

## Creating new prompt cards

Use the [prompt card template](../templates/) as a starting point when authoring new prompts. Follow the structure defined above to ensure consistency across the library.

## Related resources

- [vivainsights R package](https://microsoft.github.io/vivainsights/)
- [vivainsights Python package](https://microsoft.github.io/vivainsights-py/)
- [Viva Insights Sample Code Library](https://microsoft.github.io/viva-insights-sample-code/)
- [Copilot Analytics All-in-one Dashboard](https://github.com/microsoft/AI-in-One-Dashboard)
