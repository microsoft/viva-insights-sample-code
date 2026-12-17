# Runs inside the existing base-R runner; inputs here are committed synthetic fixtures.
utility <- file.path(repo, "examples", "utility-r")
source(file.path(utility, "query-export-contracts.R"))
expect_error <- function(code, pattern) {
  error <- tryCatch({ force(code); NULL }, error = conditionMessage)
  stopifnot(!is.null(error), grepl(pattern, error))
}
bundle <- lapply(names(query_export_headers), function(path)
  read.csv(file.path(utility, "_data", path), check.names = FALSE,
           stringsAsFactors = FALSE))
names(bundle) <- names(query_export_headers)
super_helpers <- new.env()
sys.source(file.path(utility, "copilot-super-panel-helpers.R"), super_helpers)
test("all nine synthetic exports have independently specified ordered headers", {
  stopifnot(length(query_export_headers) == 9L)
  validate_query_bundle(bundle)
})
test("current-layout Agent exports and Person query Copilot columns keep their contract", {
  agent_bundle <- lapply(names(agent_query_headers), function(path)
    read.csv(file.path(utility, "_data", path), check.names = FALSE,
             stringsAsFactors = FALSE))
  names(agent_bundle) <- names(agent_query_headers)
  validate_query_bundle(agent_bundle, agent_query_headers)
  activity <- agent_bundle[["agent-query/PersonAgentActivityMetrics.csv"]]
  person_query <- bundle[["person-query/PersonQuery.csv"]]
  dates <- as.Date(person_query$MetricDate)
  window <- dates >= min(as.Date(activity$MetricDate))
  actions <- person_query$Total_Copilot_actions_taken
  stopifnot(!anyDuplicated(activity[c("PersonId", "AgentId", "MetricDate")]),
            all(format(as.Date(activity$MetricDate), "%w") == "0"),
            all(activity$`Conversational agent sessions` >= 1),
            sum(!unique(activity$PersonId) %in% person_query$PersonId) == 3L,
            all(is.na(actions[!window])),
            any(is.na(actions[window])),
            all(actions[window & person_query$Total_Copilot_enabled_days == 0] == 0,
                na.rm = TRUE))
})
test("super panel joins all product files without multiplying person-weeks", {
  joined <- super_helpers$build_copilot_super_panel(file.path(utility, "_data"))
  panel <- joined$panel
  person_query <- bundle[["person-query/PersonQuery.csv"]]
  m365 <- bundle[["consumption-query/PersonM365CreditsMetrics.csv"]]
  m365$MetricDate <- as.Date(m365$MetricDate)
  m365$WeekStart <- super_helpers$week_start_sunday(m365$MetricDate)
  expected_services <- aggregate(ServiceName ~ PersonId + WeekStart, m365,
                                 function(x) length(unique(x)))
  service_match <- match(paste(joined$m365_weekly$PersonId,
                               joined$m365_weekly$MetricDate),
                         paste(expected_services$PersonId,
                               expected_services$WeekStart))
  stopifnot(nrow(panel) == nrow(person_query),
            !anyDuplicated(panel[c("PersonId", "MetricDate")]),
            anyDuplicated(m365[c("PersonId", "MetricDate")]) > 0L,
            !anyDuplicated(joined$m365_weekly[c("PersonId", "MetricDate")]),
            !anyDuplicated(joined$github_activity_weekly[c("PersonId", "MetricDate")]),
            !anyDuplicated(joined$github_feature_weekly[c("PersonId", "MetricDate")]),
            max(joined$m365_weekly$m365_observed_days) == 5L,
            max(joined$github_activity_weekly$github_observed_days) == 5L,
            max(joined$github_credits_weekly$github_credit_days) > 1L,
            max(joined$m365_weekly$m365_active_days) > 1L,
            max(joined$github_activity_weekly$github_active_days) > 1L,
            all(!is.na(service_match)),
            all(joined$m365_weekly$m365_service_count ==
                  expected_services$ServiceName[service_match]),
            all(c("m365_credits", "m365_sessions", "github_credits",
                  "github_code_acceptances", "github_chat_requests",
                  "github_feature_usage_count", "github_language_model_usage_count",
                  "github_model_feature_usage_count") %in% names(panel)),
            all(joined$m365_weekly$PersonId %in% person_query$PersonId),
            all(joined$github_activity_weekly$PersonId %in% person_query$PersonId))
})
test("consumption setup derives product mix and enabled population from people", {
  rmd_lines <- readLines(file.path(utility,
                                   "copilot-consumption-ways-of-working-simulation.Rmd"))
  setup_start <- grep("^```\\{r setup", rmd_lines)[1] + 1L
  setup_end <- which(seq_along(rmd_lines) > setup_start &
                       rmd_lines == "```")[1] - 1L
  env <- new.env()
  old <- getwd()
  tryCatch({
    setwd(utility)
    eval(parse(text = rmd_lines[setup_start:setup_end]), env)
  }, finally = setwd(old))
  stopifnot("ProductUsageMix" %in% names(env$person_base),
            setequal(levels(env$person_base$ProductUsageMix),
                     c("Observed both", "Observed M365 only",
                       "Observed GitHub only", "No observed product use")),
            all(table(env$person_base$ProductUsageMix) >= 10L),
            !any(grepl("non.?users?", levels(env$person_base$ProductUsageMix),
                       ignore.case = TRUE)),
            all(env$person_base$weekly_m365_credits[
              env$person_base$m365_observed_weeks > 0] ==
                env$person_base$total_m365_credits[
                  env$person_base$m365_observed_weeks > 0] /
                env$person_base$m365_observed_weeks[
                  env$person_base$m365_observed_weeks > 0]),
            all(env$person_base$active_weeks ==
                  vapply(env$person_base$PersonId, function(id) {
                    sum(with(env$person_week[env$person_week$PersonId == id, ],
                             m365_credits > 0 | m365_sessions > 0),
                        na.rm = TRUE)
                  }, numeric(1))),
            env$overall$Licensed ==
              env$publication_count(sum(env$person_base$M365EnabledUser),
                                    nrow(env$person_base)))
})
test("rename drop extra and order mutations fail before any output is written", {
  for (path in names(bundle)) for (mutation in c("rename", "drop", "extra", "order")) {
    bad <- bundle
    if (mutation == "rename") names(bad[[path]])[3] <- "Agent adoption TYPO"
    if (mutation == "drop") bad[[path]] <- bad[[path]][-3]
    if (mutation == "extra") bad[[path]]$Fabricated <- 0
    if (mutation == "order") bad[[path]] <- bad[[path]][c(2, 1, 3:ncol(bad[[path]]))]
    dest <- file.path(root, "rejected-schema")
    expect_error(write_query_bundle(bad, dest), "header contract")
    stopifnot(!file.exists(dest))
  }
})
test("bundle write validation includes late-file delimiter failures", {
  bad <- bundle
  bad[[9]]$Feature[1] <- "synthetic,invalid"
  dest <- file.path(root, "rejected-delimiter")
  expect_error(write_query_bundle(bad, dest), "delimiter")
  stopifnot(!file.exists(dest))
})
consumption <- new.env()
lines <- readLines(file.path(utility, "copilot-consumption-ways-of-working-simulation.Rmd"))
start <- grep("^```\\{r setup", lines)[1] + 1L
end <- grep("^super <-", lines)[1] - 1L
eval(parse(text = lines[start:end]), consumption)
test("publication floors count distinct people and suppress complementary cells", {
  d <- data.frame(PersonId = sprintf("synthetic-%02d", 1:20),
                  Group = rep(c("A", "B"), each = 10), Credits = 1)
  stopifnot(nrow(consumption$publication_partition(d, "Group", "Credits")) == 20L,
            nrow(consumption$publication_partition(d[-1, ], "Group", "Credits")) == 0L,
            nrow(consumption$publication_partition(rbind(d[1:9, ], d[1:9, ]),
                                                   "Group", "Credits")) == 0L)
  d$Credits[1] <- 0
  stopifnot(nrow(consumption$publication_partition(d, "Group", "Credits")) == 0L)
  stopifnot(is.na(consumption$publication_count(10, 19)),
            consumption$publication_count(10, 20) == 10,
            is.na(consumption$publication_count(9, 20)),
            is.na(consumption$publication_count(0, 9)))
  d$Group[1] <- NA
  stopifnot(nrow(consumption$publication_partition(d, "Group")) == 0L)
  d$PersonId[1] <- NA
  stopifnot(nrow(consumption$publication_partition(d, "Group")) == 0L)
})
test("zero through nine sessions remain limited rather than standard cost", {
  profiles <- consumption$consumption_profile(rep("Lower credit", 12),
                                              c(0:10, NA), rep("Standard cost per session", 12))
  stopifnot(all(profiles[c(1:10, 12)] == "Limited M365 sessions"),
            profiles[11] == "Lower credit, standard cost/session")
})
github <- new.env()
helper <- readLines(file.path(utility, "github-developer-experience-helpers.R"))
eval(parse(text = helper[1:(grep("^super_panel_inputs <-", helper)[1] - 1L)]), github)
test("weekly enabled days override metadata and completeness defaults unknown", {
  p <- data.frame(PersonId = c("synthetic-a", "synthetic-b", "synthetic-c"),
                  Week = as.Date("2026-06-07"), Total_Copilot_enabled_days = c(7, 0, NA),
                  IsCopilotLicensed = TRUE)
  cov <- github$derive_m365_coverage(p)
  stopifnot(identical(cov$M365_eligible, c(TRUE, FALSE, NA)),
            all(is.na(cov$M365_complete)),
            all(is.na(github$observed_or_missing(c(NA, 10, 0),
                                                cov$M365_eligible, cov$M365_complete))))
  evidence <- data.frame(PersonId = p$PersonId, Week = p$Week, Complete = TRUE,
                         Covered_days = 5, Evidence_source = "Independent synthetic test ledger")
  cov <- github$derive_m365_coverage(p, evidence)
  values <- github$observed_or_missing(c(NA, 10, 0), cov$M365_eligible, cov$M365_complete)
  stopifnot(values[1] == 0, all(is.na(values[2:3])))
  evidence$Evidence_source[1] <- ""
  expect_error(github$derive_m365_coverage(p, evidence), "not TRUE")
})
test("GitHub disclosure withholds entire partitions and unsafe complements", {
  stopifnot(nrow(github$disclose_partition(data.frame(People = c(10, 9)))) == 0,
            nrow(github$disclose_partition(data.frame(People = c(10, 10)))) == 2,
            !github$disclosable_split(19, 10), github$disclosable_split(20, 10),
            github$missing_label(NA_character_) == "Unknown / not supplied")
})
test("removed M365 person-week stays unknown and unequal breakdowns remain loadable", {
  copy <- file.path(root, "mutated-fixtures")
  for (path in names(bundle)) {
    target <- file.path(copy, "_data", path)
    dir.create(dirname(target), recursive = TRUE, showWarnings = FALSE)
    file.copy(file.path(utility, "_data", path), target)
  }
  mpath <- file.path(copy, "_data", "consumption-query", "PersonM365CreditsMetrics.csv")
  m <- read.csv(mpath, check.names = FALSE)
  victim <- m$PersonId[nrow(m)]
  week <- github$week_start(m$MetricDate[nrow(m)])
  m <- m[!(m$PersonId == victim & github$week_start(m$MetricDate) == week), ]
  write.csv(m, mpath, row.names = FALSE, na = "")
  fpath <- file.path(copy, "_data", "github-query", "GitHubActivityBreakdownByFeatureMetrics.csv")
  f <- read.csv(fpath, check.names = FALSE)
  f[["Feature Usage Count"]][1] <- f[["Feature Usage Count"]][1] + 1
  write.csv(f, fpath, row.names = FALSE)
  old <- getwd()
  result <- new.env()
  tryCatch({
    setwd(copy)
    sys.source(file.path(utility, "github-developer-experience-helpers.R"), result)
  }, finally = setwd(old))
  row <- result$m365_product_weeks
  row <- row[row$PersonId == victim & row$Week == week, ]
  stopifnot(nrow(row) == 1L, is.na(row$M365_complete),
            is.na(github$observed_or_missing(NA_real_, row$M365_eligible, row$M365_complete)))
})
test("Consumption keeps missing weeks unknown and GitHub units cannot affect M365 bands", {
  setup_end <- which(seq_along(lines) > start & lines == "```")[1] - 1L
  run_setup <- function(directory) {
    env <- new.env()
    old <- getwd()
    tryCatch({
      setwd(directory)
      eval(parse(text = lines[start:setup_end]), env)
    }, finally = setwd(old))
    env
  }
  baseline <- run_setup(copy)
  removed <- baseline$person_week
  removed <- removed[removed$PersonId == victim & removed$MetricDate == week, ]
  stopifnot(nrow(removed) == 1, is.na(removed$m365_credits), is.na(removed$m365_sessions))
  gpath <- file.path(copy, "_data", "consumption-query", "PersonGitHubCreditsMetrics.csv")
  g <- read.csv(gpath, check.names = FALSE)
  g[["Total GitHub AI Credits used"]] <- g[["Total GitHub AI Credits used"]] * 1000
  write.csv(g, gpath, row.names = FALSE)
  scaled <- run_setup(copy)
  cols <- c("PersonId", "weekly_m365_credits", "CreditQuartile", "CreditBand",
            "ConsumptionProfile", "credits_per_m365_session")
  stopifnot(identical(baseline$person_base[cols], scaled$person_base[cols]),
            all(baseline$person_base$ConsumptionProfile[
              baseline$person_base$total_m365_sessions < 10] == "Limited M365 sessions"))
})
test("overlapping supports reject one-person contributors and membership complements", {
  d <- data.frame(PersonId = sprintf("synthetic-%02d", 1:20),
                  Service = "A", Credits = 1)
  stopifnot(github$support_release_safe(d, "Service", "Credits", d$PersonId))
  overlapping <- rbind(d, transform(d[1:19, ], Service = "B"))
  stopifnot(!github$support_release_safe(overlapping, "Service", "Credits", d$PersonId))
  d$Credits <- c(77, rep(0, 19))
  stopifnot(!github$support_release_safe(d, "Service", "Credits", d$PersonId))
})
load_github <- function(directory) {
  env <- new.env()
  old <- getwd()
  tryCatch({
    setwd(directory)
    sys.source(file.path(utility, "github-developer-experience-helpers.R"), env)
  }, finally = setwd(old))
  env
}
test("developer service totals are invariant to non-developer volume changes", {
  m <- bundle[["consumption-query/PersonM365CreditsMetrics.csv"]]
  m$ServiceName <- "SyntheticService"
  write.csv(m, mpath, row.names = FALSE, na = "")
  before <- load_github(copy)
  stopifnot(nrow(before$m365_service_mix) > 0,
            all(before$m365_service_source$PersonId %in% before$developer_ids))
  other <- !m$PersonId %in% before$developer_ids
  stopifnot(any(other))
  m[["Total Copilot Credits used"]][other] <- m[["Total Copilot Credits used"]][other] * 1000
  m[["Session count"]][other] <- m[["Session count"]][other] * 1000
  write.csv(m, mpath, row.names = FALSE, na = "")
  after <- load_github(copy)
  stopifnot(identical(before$m365_service_mix, after$m365_service_mix))
})
test("all linked HR margins and one-contributor service totals are withheld", {
  ppath <- file.path(copy, "_data", "person-query", "PersonQuery.csv")
  p <- bundle[["person-query/PersonQuery.csv"]]
  ids <- sort(unique(p$PersonId[p$IsDeveloper == "Yes"]))
  stopifnot(length(ids) == 360L)
  index <- match(p$PersonId, ids)
  dev <- !is.na(index)
  p$Team[dev] <- ifelse(index[dev] <= 180, "SyntheticTeamA", "SyntheticTeamB")
  p$Role[dev] <- ifelse(index[dev] <= 90 | (index[dev] > 180 & index[dev] <= 351),
                        "PrivacyRoleA", "PrivacyRoleB")
  write.csv(p, ppath, row.names = FALSE)
  m <- bundle[["consumption-query/PersonM365CreditsMetrics.csv"]]
  m[["Session count"]] <- 0
  m[["Total Copilot Credits used"]] <- 0
  one <- which(m$PersonId %in% ids & as.Date(m$MetricDate) >= as.Date("2026-05-10"))[1]
  m[["Session count"]][one] <- 1
  m[["Total Copilot Credits used"]][one] <- 9876543
  write.csv(m, mpath, row.names = FALSE, na = "")
  g <- bundle[["consumption-query/PersonGitHubCreditsMetrics.csv"]]
  g[["Total GitHub AI Credits used"]] <- 0
  g[["Total GitHub AI Credits used"]][which(g$PersonId %in% ids &
     as.Date(g$MetricDate) >= as.Date("2026-05-10"))[1]] <- 8765432
  write.csv(g, gpath, row.names = FALSE, na = "")
  adversarial <- load_github(copy)
  stopifnot(!adversarial$hr_release_safe, !adversarial$m365_service_safe,
            nrow(adversarial$team_context) == 0,
            nrow(adversarial$composition_counts) == 0,
            nrow(adversarial$role_context) == 0,
            # The heavy-use team and role margins are HR margins over the same
            # people, so they join the shared release family. Publishing them
            # while the family is withheld would expose a suppressed group by
            # differencing. This ran green before they joined the gate.
            nrow(adversarial$heavy_team_concentration) == 0,
            nrow(adversarial$heavy_role_concentration) == 0,
            !grepl("PrivacyRole", adversarial$heavy_confound_note),
            nrow(adversarial$m365_service_mix) == 0,
            !adversarial$credit_release_safe[["GH"]],
            all(is.na(adversarial$team_league$GH_intensity)),
            all(grepl("unavailable", adversarial$product_summary[["Credits / developer / week (mean)"]])))
  if (exists("cli") && "--render-demos" %in% cli) {
    for (name in c("github-copilot-developer-productivity-simulation.Rmd",
                   "github-copilot-developer-productivity-navigation.js",
                   "github-developer-experience-helpers.R"))
      file.copy(file.path(utility, name), file.path(copy, name), overwrite = TRUE)
    html <- rmarkdown::render(file.path(copy, "github-copilot-developer-productivity-simulation.Rmd"),
                             output_file = "adversarial-publication.html", quiet = TRUE)
    text <- readLines(html, warn = FALSE)
    navigation <- readLines(file.path(copy, "github-copilot-developer-productivity-navigation.js"))
    stopifnot(!any(grepl("PrivacyRoleA|PrivacyRoleB|9,876,543|9876543|8765432|8,765,432", text)),
              any(grepl("Unavailable: independent coverage", text, fixed = TRUE)),
              grepl(paste(navigation, collapse = "\n"), paste(text, collapse = "\n"), fixed = TRUE))
  }
})
test("reuse guidance rejects old coverage equality and real-adapter promises", {
  guide <- readLines(file.path(utility, "copilot-consumption-github-demo-reports.md"))
  stopifnot(!any(grepl("missing row is no provisioning|so they reconcile with", guide)),
            any(grepl("independent|independently", guide)),
            any(grepl("synthetic", guide)),
            any(grepl("credits-only", guide)))
  for (path in c("frontier-analytics/prompts/copilot-dashboards/consumption-dashboard.md",
                 "_pages/frontier-analytics-prompt-consumption-dashboard.md")) {
    prose <- readLines(file.path(repo, path))
    stopifnot(!any(grepl("Build from credits and sessions only", prose)),
              any(grepl("supported M365 credits panels", prose)))
  }
})
stage_fixtures <- function(name) {
  dest <- file.path(root, name)
  for (path in names(bundle)) {
    target <- file.path(dest, "_data", path)
    dir.create(dirname(target), recursive = TRUE, showWarnings = FALSE)
    stopifnot(file.copy(file.path(utility, "_data", path), target))
  }
  dest
}
# Smallest number of developers sharing an identical pattern of cell membership.
# support_release_safe requires this to reach the privacy floor, which is exactly
# what a fresh per-person-day category draw destroys.
signature_floor <- function(data, groups, parent_ids) {
  cells <- interaction(data[groups], drop = TRUE, lex.order = TRUE)
  memberships <- setNames(rep("", length(parent_ids)), parent_ids)
  for (cell in levels(cells)) {
    observed <- unique(data$PersonId[cells == cell])
    memberships[observed] <- paste0(memberships[observed], "|", cell)
  }
  min(table(memberships))
}
breakdown_groups <- list(
  list(file = "GitHubActivityBreakdownByFeatureMetrics.csv", source = "baseline_feature_daily",
       groups = "Feature", measure = "Feature Usage Count"),
  list(file = "GitHubActivityBreakdownByModelFeatureMetrics.csv", source = "baseline_model_feature_daily",
       groups = c("Model", "Feature"), measure = "Usage count by model and feature"),
  list(file = "GitHubActivityBreakdownByLanguageModelMetrics.csv", source = "baseline_language_model_daily",
       groups = c("Language", "Model"), measure = "Usage count by language and model"),
  list(file = "GitHubActivityBreakdownByLanguageFeatureMetrics.csv", source = "baseline_language_feature_daily",
       groups = c("Language", "Feature"), measure = "Usage count by language and feature"))
test("breakdown margins and cross-tabs are released for the committed fixtures", {
  released <- load_github(stage_fixtures("breakdown-released"))
  mixes <- list(Feature = released$feature_mix, Model = released$model_mix,
                Language = released$language_mix, ModelFeature = released$model_feature_mix,
                LanguageModel = released$language_model_mix,
                LanguageFeature = released$language_feature_mix)
  stopifnot(released$breakdown_safe,
            all(vapply(mixes, nrow, integer(1)) > 0L),
            all(vapply(mixes, function(x) all(x$People >= 10L), logical(1))),
            nrow(released$feature_mix) >= 5L, nrow(released$model_mix) >= 2L,
            nrow(released$language_mix) >= 5L, nrow(released$model_feature_mix) >= 10L,
            nrow(released$language_model_mix) >= 10L,
            nrow(released$language_feature_mix) >= 10L)
  for (spec in breakdown_groups) {
    source <- released[[spec$source]]
    stopifnot(released$support_release_safe(source, spec$groups, spec$measure,
                                            released$developer_ids),
              signature_floor(source, spec$groups, released$developer_ids) >= 10L)
  }
  page <- paste(readLines(file.path(utility,
    "github-copilot-developer-productivity-simulation.html"), warn = FALSE), collapse = "")
  # Only the ranked cross-tab cells are published as HTML text; the margins are
  # published as chart images, so assert against what the tables actually print.
  top_rows <- function(x, n = 15L) x[order(-x$Count), ][seq_len(min(n, nrow(x))), ]
  shown <- c(top_rows(released$model_feature_mix)$Model,
             top_rows(released$model_feature_mix)$Feature,
             top_rows(released$language_model_mix)$Language,
             top_rows(released$language_model_mix)$Model,
             top_rows(released$language_feature_mix, 20L)$Language,
             top_rows(released$language_feature_mix, 20L)$Feature)
  stopifnot(!grepl("GitHub breakdowns unavailable or withheld", page, fixed = TRUE),
            grepl("Largest reportable Model x Feature cells", page, fixed = TRUE),
            grepl("Largest reportable Language x Model cells", page, fixed = TRUE),
            grepl("Largest reportable Language x Feature cells", page, fixed = TRUE),
            length(unique(shown)) >= 6L,
            all(vapply(unique(shown), function(x) grepl(x, page, fixed = TRUE), logical(1))))
})
test("developer presentation distinguishes recorded use from complete observation", {
  stopifnot(released$github_active_n == 184L,
            released$github_observed_n == 268L,
            sum(released$github_use_counts$People) == nrow(released$baseline),
            all(released$github_use_counts$People >= released$MIN_GROUP_N),
            all(released$github_use_counts$Share ==
                  released$github_use_counts$People / nrow(released$baseline)))
  rmd <- paste(readLines(file.path(utility,
    "github-copilot-developer-productivity-simulation.Rmd")), collapse = "\n")
  stopifnot(!grepl("GitHub observed developers", rmd, fixed = TRUE),
            # The standalone AI page is dissolved; coverage detail moves to a
            # More dropdown page and network breadth becomes its own top page.
            !grepl('AI {#ai-use-and-query-coverage}', rmd, fixed = TRUE),
            grepl('GitHub coverage {#github-coverage data-navmenu="More"}', rmd, fixed = TRUE),
            grepl('href="#network"', rmd, fixed = TRUE),
            grepl('data-navmenu="More"', rmd, fixed = TRUE),
            !grepl("min-width:700px", rmd, fixed = TRUE))
})
test("heavy GitHub group reconciles to the observed population and reports the observed-denominator share", {
  env <- load_github(stage_fixtures("heavy-github-group"))
  # The three groups partition exactly the GitHub-observed population (GH_all_valid),
  # never the full roster and never the recorded-use subset alone.
  stopifnot(env$HEAVY_GITHUB_SHARE == 0.20,
            setequal(levels(env$gh_observed$GH_intensity),
                     c("Heavy GitHub use", "Other recorded use", "No recorded use")),
            nrow(env$gh_observed) == env$github_observed_n,
            env$github_observed_n == 268L,
            env$github_recorded_n == 184L,
            env$heavy_github_n == 37L,
            sum(env$gh_intensity_counts$People) == nrow(env$gh_observed),
            # No group falls below the floor for the committed fixtures.
            all(env$gh_intensity_counts$People >= env$MIN_GROUP_N))
  counts <- table(env$gh_observed$GH_intensity)
  stopifnot(counts[["Heavy GitHub use"]] == 37L,
            counts[["Other recorded use"]] == 147L,
            counts[["No recorded use"]] == 84L,
            sum(counts) == 268L)
  # Developers with no recorded use are their own group, never recoded as heavy
  # or light; the recorded-use subset equals heavy + other recorded.
  stopifnot(sum(env$gh_observed$GH_active_days > 0) == env$github_recorded_n,
            counts[["Heavy GitHub use"]] + counts[["Other recorded use"]] ==
              env$github_recorded_n)
  # Headline share uses the observed denominator (13.8% of 268), NOT the
  # recorded-use denominator (the population used to set the threshold).
  stopifnot(abs(env$heavy_github_share - 37 / 268) < 1e-9,
            abs(env$heavy_github_share - 0.138) < 5e-4,
            abs(env$heavy_github_n / env$github_recorded_n - 0.20) < 0.03)
  stopifnot(env$heavy_github_share != env$heavy_github_n / env$github_recorded_n)
  stopifnot(grepl("80 percentile", env$HEAVY_GITHUB_RULE, fixed = TRUE),
            grepl("All ties", env$HEAVY_GITHUB_RULE, fixed = TRUE),
            !grepl("268|184", env$HEAVY_GITHUB_RULE),
            grepl("withheld", env$heavy_confound_note, fixed = TRUE))
})
test("heavy-group concentration withholds linked sub-floor intersections even after pooling", {
  env <- load_github(stage_fixtures("heavy-github-concentration"))
  # Local pooling clears the margin floor, but the joint release must still
  # reject small heavy Team x Role cells and their unresolved complements.
  tc <- env$heavy_concentration("Team")
  stopifnot(nrow(tc) > 0,
            sum(tc$`Heavy GitHub users`) == env$heavy_github_n,
            all(mapply(env$disclosable_split, tc$`Recorded-use developers`,
                       tc$`Heavy GitHub users`)),
            "Developer Experience" %in% tc$Group,
            "Other (pooled)" %in% tc$Group)
  rc <- env$heavy_concentration("Role")
  stopifnot(nrow(rc) > 0, sum(rc$`Heavy GitHub users`) == env$heavy_github_n,
            !env$heavy_composition_safe,
            nrow(env$heavy_team_concentration) == 0L,
            nrow(env$heavy_role_concentration) == 0L)
  # If a whole intensity group is forced below the floor, the partition is
  # withheld entirely rather than published in part.
  forced <- env$gh_observed
  forced$GH_intensity <- as.character(forced$GH_intensity)
  heavy_ids <- which(forced$GH_intensity == "Heavy GitHub use")
  forced$GH_intensity[heavy_ids[-(1:5)]] <- "Other recorded use"
  withheld <- env$disclose_partition(
    as.data.frame(table(forced$GH_intensity), responseName = "People") |>
      subset(People > 0))
  stopifnot(nrow(withheld) == 0L)
})
test("heavy threshold includes boundary ties and handles equal or empty recorded cohorts", {
  d <- data.frame(GH_active_days = rep(1, 20), GH_accepted = 1:20, GH_chats = 0)
  stopifnot(sum(github$github_intensity(d) == "Heavy GitHub use") == 4L)
  d$GH_accepted <- c(1:14, rep(20, 6))
  stopifnot(sum(github$github_intensity(d) == "Heavy GitHub use") == 6L)
  d$GH_accepted <- 1
  stopifnot(all(github$github_intensity(d) == "Heavy GitHub use"))
  d$GH_active_days <- 0
  stopifnot(all(github$github_intensity(d) == "No recorded use"),
            length(github$github_intensity(d[0, ])) == 0L)
})
test("joint heavy margins cannot reveal one person by subtracting team from role", {
  cells <- data.frame(
    Team = c("A", "A", "B", "B", "B", "B", "C", "C"),
    Role = c("X", "X", "X", "X", "Y", "Y", "X", "Y"),
    GH_intensity = c("Heavy GitHub use", "Other recorded use",
                     "Heavy GitHub use", "Other recorded use",
                     "Heavy GitHub use", "Other recorded use",
                     "Other recorded use", "Other recorded use"),
    People = c(10, 60, 1, 29, 19, 21, 30, 40))
  d <- cells[rep(seq_len(nrow(cells)), cells$People), ]
  d$PersonId <- paste0("synthetic-joint-", seq_len(nrow(d)))
  margins <- lapply(c("Team", "Role"), function(a)
    d |> dplyr::count(.data[[a]], GH_intensity, name = "People"))
  stopifnot(all(vapply(margins, function(m)
    nrow(github$disclose_partition(m)) > 0L, logical(1))),
    !github$heavy_hr_release_safe(d, d))
  # A safe fixture must remain publishable; the fix is not unconditional hiding.
  cells$People <- c(10, 60, 10, 20, 20, 20, 30, 40)
  safe <- cells[rep(seq_len(nrow(cells)), cells$People), ]
  safe$PersonId <- paste0("synthetic-safe-", seq_len(nrow(safe)))
  stopifnot(github$heavy_hr_release_safe(safe, safe),
            !github$heavy_hr_release_safe(safe, safe[-1, ]))
})
test("withheld intensity counts never reappear in rendered overview or pillar prose", {
  env <- load_github(stage_fixtures("heavy-publication-text"))
  rmd <- readLines(file.path(utility, "github-copilot-developer-productivity-simulation.Rmd"))
  overview <- rmd[grep("^Overview$", rmd):(
    grep("^### Where should we look", rmd) - 1L)]
  contexts <- rmd[grep("^### Role and team context", rmd):(
    grep("^### Weekly trends and valid", rmd) - 1L)]
  inline <- regmatches(rmd, gregexpr("`r [^`]+`", rmd))
  inline <- unlist(inline, use.names = FALSE)
  affected <- inline[grepl("heavy_github|github_recorded|github_observed|HEAVY_GITHUB|heavy_confound", inline)]
  refresh <- function() eval(parse(text = helper[
    grep("^joint_counts <-", helper):(grep("^work_summary <-", helper) - 1L)]), env)
  render_public <- function() {
    old_options <- knitr::opts_chunk$get()
    on.exit(knitr::opts_chunk$set(old_options), add = TRUE)
    knitr::opts_chunk$set(echo = FALSE)
    text <- paste(knitr::knit(text = c(overview, contexts, affected),
                              envir = env, quiet = TRUE), collapse = "\n")
    # Random base64 digits are not displayed counts; keep captions and prose.
    gsub('data:image/[^"[:space:]]+', '<embedded-chart>', text)
  }
  forced <- which(env$gh_observed$GH_intensity == "Heavy GitHub use")
  env$gh_observed$GH_intensity[forced[-seq_len(5)]] <- "Other recorded use"
  refresh()
  text <- render_public()
  stopifnot(!env$gh_intensity_release$safe,
            is.na(env$heavy_github_n), is.na(env$github_recorded_n),
            is.na(env$heavy_github_share),
            nrow(env$interval_data(env$gh_observed, "Collaboration_hours", "GH_intensity")) == 0L,
            !grepl("(?<![[:digit:].])5(?![[:digit:].])", text, perl = TRUE),
            grepl("withheld", text))
  # Observe all but five developers: neither 355 nor its five-person complement
  # may return through definitions, captions, KPI details or comparison charts.
  original <- load_github(stage_fixtures("heavy-coverage-text"))
  env$gh_observed <- original$gh_observed
  ids <- setdiff(env$baseline$PersonId, env$gh_observed$PersonId)[seq_len(87)]
  extra <- env$gh_observed[rep(which(env$gh_observed$GH_active_days == 0)[1], 87), ]
  extra$PersonId <- ids
  for (attribute in c("Team", "Role")) {
    extra[[attribute]] <- env$baseline[[attribute]][match(ids, env$baseline$PersonId)]
  }
  env$gh_observed <- dplyr::bind_rows(env$gh_observed, extra)
  env$baseline$GH_use[env$baseline$PersonId %in% ids] <- "No GitHub use recorded"
  refresh()
  text <- render_public()
  stopifnot(nrow(env$gh_observed) == 355L,
            !env$gh_intensity_release$safe, is.na(env$github_observed_n),
            !env$hr_release_safe, nrow(env$role_context) == 0L,
            nrow(env$team_joint_context) == 0L,
            nrow(env$interval_data(env$gh_observed, "Collaboration_hours", "GH_intensity")) == 0L,
            !grepl("(?<![[:digit:].])(5|355)(?![[:digit:].])", text, perl = TRUE),
            grepl("withheld", text))
})
test("the developer report never reuses the canonical usage-segment names", {
  rmd <- paste(readLines(file.path(utility,
    "github-copilot-developer-productivity-simulation.Rmd")), collapse = "\n")
  page <- paste(readLines(file.path(utility,
    "github-copilot-developer-productivity-simulation.html"), warn = FALSE),
    collapse = "")
  env <- load_github(stage_fixtures("heavy-github-names"))
  # These labels belong to vivainsights::identify_usage_segments(); reusing them
  # for the GitHub-intensity grouping was deliberately avoided.
  canonical <- c("Power User", "Habitual User", "Novice User", "Low User")
  for (name in canonical) {
    stopifnot(!grepl(name, rmd, fixed = TRUE),
              !grepl(name, page, fixed = TRUE))
  }
  stopifnot(!any(canonical %in% levels(env$gh_observed$GH_intensity)),
            all(levels(env$gh_observed$GH_intensity) %in%
                  c("Heavy GitHub use", "Other recorded use", "No recorded use")),
            grepl("Heavy GitHub use", page, fixed = TRUE))
})
test("responsive tables retain every row and escape labels and cell contents", {
  rows <- data.frame(Label = sprintf("ui-row-%02d", 1:12), Value = seq_len(12),
                     check.names = FALSE)
  names(rows)[1] <- "<unsafe-header>"
  rows[1, 1] <- '<img src=x onerror="alert(1)">'
  output <- paste(capture.output(released$html_table(rows, "<unsafe-caption>")), collapse = "\n")
  stopifnot(grepl('scope="col"', output, fixed = TRUE),
            grepl('class="mobile-label"', output, fixed = TRUE),
            grepl("Show remaining 2 rows (12 total)", output, fixed = TRUE),
            grepl("&lt;unsafe-header&gt;", output, fixed = TRUE),
            grepl("&lt;unsafe-caption&gt;", output, fixed = TRUE),
            grepl("&lt;img", output, fixed = TRUE),
            !grepl("<img src=x", output, fixed = TRUE),
            all(vapply(rows[2:12, 1], function(value) grepl(value, output, fixed = TRUE), logical(1))))
  withheld <- paste(capture.output(released$html_table(rows[0, ])), collapse = "\n")
  stopifnot(grepl("Unavailable: independent coverage", withheld, fixed = TRUE),
            !grepl("<table", withheld, fixed = TRUE))
})
test("responsive vector charts keep aggregate values and close graphics devices on failure", {
  before <- released$baseline
  devices <- grDevices::dev.list()
  output <- paste(capture.output(released$interval_cards(before,
    c("Collaboration_hours", "Meeting_hours"))), collapse = "\n")
  stopifnot(grepl('class="chart-grid"', output, fixed = TRUE),
            grepl("data:image/svg+xml;base64,", output, fixed = TRUE),
            !grepl("PersonId", output, fixed = TRUE),
            identical(before, released$baseline),
            identical(devices, grDevices::dev.list()))
  plot <- released$interval_plot(before, "Collaboration_hours",
    title = "<untrusted-title>", subtitle = "Median and middle half")
  responsive <- paste(capture.output(released$render_chart(plot)), collapse = "\n")
  stopifnot(grepl('media="(max-width: 767px)"', responsive, fixed = TRUE),
            grepl('media="(max-width: 1199px)"', responsive, fixed = TRUE),
            grepl("&lt;untrusted-title&gt;", responsive, fixed = TRUE),
            identical(devices, grDevices::dev.list()))
  files <- list.files(tempdir(), pattern = "\\.svg$")
  invalid <- ggplot2::ggplot(data.frame(x = 1), ggplot2::aes(x = x, y = absent_ui_field)) +
    ggplot2::geom_point()
  expect_error(released$chart_image_uri(invalid, 4, 3), "absent_ui_field")
  stopifnot(identical(devices, grDevices::dev.list()),
            identical(files, list.files(tempdir(), pattern = "\\.svg$")))
})
test("per-person-day category redraws lose the shared support and stay withheld", {
  redrawn <- stage_fixtures("breakdown-redrawn")
  set.seed(20260917L)
  for (spec in breakdown_groups) {
    path <- file.path(redrawn, "_data", "github-query", spec$file)
    d <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    for (column in spec$groups) {
      vocabulary <- sort(unique(d[[column]]))
      # Each person draws a private subset, then each row draws inside it: the
      # per-person-day allocation the generator used to produce.
      subsets <- lapply(unique(d$PersonId), function(p)
        sample(vocabulary, sample(2:max(2L, length(vocabulary) - 2L), 1L)))
      names(subsets) <- unique(d$PersonId)
      d[[column]] <- vapply(seq_len(nrow(d)),
        function(i) sample(subsets[[d$PersonId[i]]], 1L), character(1))
    }
    keys <- c("PersonId", "MetricDate", spec$groups)
    d <- aggregate(d[spec$measure], d[keys], sum)[, c(keys, spec$measure)]
    write.csv(d, path, row.names = FALSE)
  }
  scrambled <- load_github(redrawn)
  stopifnot(!scrambled$breakdown_safe,
            nrow(scrambled$feature_mix) == 0L, nrow(scrambled$model_mix) == 0L,
            nrow(scrambled$language_mix) == 0L, nrow(scrambled$model_feature_mix) == 0L,
            nrow(scrambled$language_model_mix) == 0L,
            nrow(scrambled$language_feature_mix) == 0L)
  floors <- vapply(breakdown_groups, function(spec)
    signature_floor(scrambled[[spec$source]], spec$groups, scrambled$developer_ids),
    integer(1))
  stopifnot(any(floors < 10L))
})
test("PeopleHistoricalId is opaque and joins only through the activity crosswalk", {
  meta <- bundle[["consumption-query/PeopleMetaData.csv"]]
  columns <- c("PersonId", "PeopleHistoricalId")
  crosswalk <- unique(rbind(
    bundle[["consumption-query/PersonM365CreditsMetrics.csv"]][, columns],
    bundle[["consumption-query/PersonGitHubCreditsMetrics.csv"]][, columns]))
  stopifnot(nrow(crosswalk) >= 10L, !anyDuplicated(crosswalk$PersonId),
            !anyDuplicated(crosswalk$PeopleHistoricalId))
  # Every constant suffix a naive reader could infer from this crosswalk, plus
  # the literal suffix an earlier revision of the generator used.
  suffixes <- c(unique(substr(crosswalk$PeopleHistoricalId,
                             nchar(crosswalk$PersonId) + 1L,
                             nchar(crosswalk$PeopleHistoricalId))), "1784160000")
  stopifnot(length(suffixes) > 1L,
            !any(outer(crosswalk$PersonId, suffixes, paste0) ==
                   crosswalk$PeopleHistoricalId),
            !any(startsWith(crosswalk$PeopleHistoricalId, crosswalk$PersonId)),
            !any(endsWith(crosswalk$PeopleHistoricalId, crosswalk$PersonId)),
            !any(mapply(grepl, crosswalk$PersonId, crosswalk$PeopleHistoricalId,
                        MoreArgs = list(fixed = TRUE))),
            !any(substr(crosswalk$PeopleHistoricalId, 1L,
                        nchar(crosswalk$PersonId)) == crosswalk$PersonId))
  # Reading the crosswalk still resolves every credit row to its metadata row.
  stopifnot(all(crosswalk$PeopleHistoricalId %in% meta$PeopleHistoricalId))
  env <- load_github(stage_fixtures("history-crosswalk"))
  stopifnot(nrow(env$person_history) == nrow(crosswalk),
            all(env$person_history$PeopleHistoricalId %in% meta$PeopleHistoricalId),
            setequal(env$person_history$PersonId, crosswalk$PersonId))
})
test("sparse GitHub credit rows never void observed activity", {
  directory <- stage_fixtures("credit-sparsity")
  env <- load_github(directory)
  weeks <- env$panel
  sparse <- weeks[weeks$GH_activity_valid & !is.na(weeks$GH_credit_days) &
                    weeks$GH_credit_days < 5L, ]
  stopifnot(nrow(sparse) >= 10L, all(sparse$GH_credit_valid),
            all(!is.na(sparse$GH_active_days)), all(!is.na(sparse$GH_suggestions)),
            all(!is.na(sparse$GH_credits)))
  quiet <- weeks[weeks$GH_activity_valid & weeks$GH_billable_days == 0L, ]
  stopifnot(nrow(quiet) >= 10L, all(quiet$GH_credit_valid), all(quiet$GH_credits == 0))
  # Losing the credit rows for an observed billable week unresolves the credit
  # measures only; the observed activity week stays valid.
  billable <- weeks[weeks$GH_activity_valid & !is.na(weeks$GH_credit_days) &
                      weeks$GH_credit_days > 0L & weeks$Week >= env$baseline_start, ]
  victim <- billable$PersonId[1]
  week <- billable$Week[1]
  path <- file.path(directory, "_data", "consumption-query",
                    "PersonGitHubCreditsMetrics.csv")
  credits <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  keep <- !(credits$PersonId == victim & env$week_start(credits$MetricDate) == week)
  stopifnot(any(!keep))
  write.csv(credits[keep, ], path, row.names = FALSE)
  after <- load_github(directory)
  row <- after$panel[after$panel$PersonId == victim & after$panel$Week == week, ]
  developer <- after$baseline[after$baseline$PersonId == victim, ]
  stopifnot(nrow(row) == 1L, row$GH_activity_valid, !row$GH_credit_valid,
            !is.na(row$GH_active_days), !is.na(row$GH_suggestions),
            !is.na(row$GH_accepted), is.na(row$GH_credits),
            nrow(developer) == 1L, developer$GH_all_valid,
            !developer$GH_credits_all_valid, !is.na(developer$GH_active_days),
            is.na(developer$GH_credits))
})

test("no published label asserts non-use from absent M365 data", {
  env <- run_setup(stage_fixtures("consumption-honest-label"))
  absent <- "No observed M365 credits"
  base <- env$person_base
  # Every label a person can carry when M365 credits are absent must say that
  # nothing was observed. "Non-user" would assert non-use from data this report
  # states is not established as complete. The cost profile, credit band, credit
  # quartile and intensity pattern all share the !positive_consumer condition,
  # so they must share the honest label rather than inventing a usage claim.
  label_columns <- c("CreditQuartile", "CreditBand", "CostPerSessionProfile",
                     "ConsumptionProfile", "IntensityPattern")
  for (column in label_columns) {
    values <- as.character(base[[column]])
    levels_present <- unique(c(values, levels(base[[column]])))
    stopifnot(!any(grepl("non.?users?", levels_present, ignore.case = TRUE)),
              all(values[!base$positive_consumer] %in%
                    c(absent, "Limited M365 sessions")))
  }
  stopifnot(sum(base$CreditQuartile == absent) > 0L,
            any(base$IntensityPattern == absent))
  # The retired CreditActivitySegment reused the canonical Power / Habitual /
  # Novice / Low ladder with report-local thresholds, which collided with the
  # vivainsights definition documented elsewhere in this repository.
  stopifnot(!"CreditActivitySegment" %in% names(base))
  rmd <- paste(readLines(file.path(utility,
    "copilot-consumption-ways-of-working-simulation.Rmd")), collapse = "\n")
  stopifnot(!grepl("CreditActivitySegment", rmd, fixed = TRUE),
            !grepl("segment_public", rmd, fixed = TRUE))
  page <- paste(readLines(file.path(utility,
    "copilot-consumption-ways-of-working-simulation.html"), warn = FALSE),
    collapse = "")
  stopifnot(!grepl("non.?users?", page, ignore.case = TRUE),
            grepl(absent, page, fixed = TRUE),
            # The report must not advertise a usage-segment ladder it does not
            # present. These labels belong to identify_usage_segments().
            !grepl("Habitual User", page, fixed = TRUE),
            !grepl("Novice User", page, fixed = TRUE))
})
test("credit concentration withholds unless the top group and its complement clear the floor", {
  cs <- consumption$concentration_share
  # A top decile of 4 people is below the floor even though the population is not.
  stopifnot(is.na(cs(rep(1, 40), 0.10)))
  # 100 equal contributors: the top decile holds exactly a tenth of the total.
  stopifnot(abs(cs(rep(1, 100), 0.10) - 0.10) < 1e-9)
  # The complement must clear the floor too, or the remainder is identifiable.
  stopifnot(is.na(cs(rep(1, 100), 0.95)))
  # Zero and non-finite values leave both the ranking and the denominator.
  stopifnot(abs(cs(c(rep(0, 50), rep(1, 100)), 0.10) - 0.10) < 1e-9,
            abs(cs(c(NA, NaN, rep(1, 100)), 0.10) - 0.10) < 1e-9)
  # Concentration tracks skew rather than population size.
  stopifnot(abs(cs(c(rep(100, 10), rep(1, 90)), 0.10) - 1000 / 1090) < 1e-9)
  stopifnot(is.na(cs(rep(1, 9), 0.10)), is.na(cs(numeric(0), 0.10)),
            is.na(cs(rep(0, 100), 0.10)))
})
test("heavy-user pattern reconciles to the population and never publishes a small band", {
  env <- run_setup(stage_fixtures("consumption-intensity"))
  summary <- env$intensity_summary
  base <- env$person_base
  stopifnot(nrow(summary) > 0,
            sum(summary$People) == nrow(base),
            all(summary$People >= env$MIN_GROUP_N),
            all(c("Heavy, sustained", "Heavy, intermittent") %in%
                  as.character(summary$IntensityPattern)))
  heavy <- base[grepl("^Heavy", base$IntensityPattern), ]
  sustained <- base[base$IntensityPattern == "Heavy, sustained", ]
  intermittent <- base[base$IntensityPattern == "Heavy, intermittent", ]
  absent <- base[base$IntensityPattern == "No observed M365 credits", ]
  stopifnot(all(heavy$weekly_m365_credits >= env$heavy_user_cut),
            all(sustained$m365_high_week_share >= env$SUSTAINED_WEEK_SHARE),
            all(intermittent$m365_high_week_share < env$SUSTAINED_WEEK_SHARE),
            all(absent$total_m365_credits == 0),
            # An unobserved week is never counted as a high-credit week.
            all(base$m365_high_weeks <= base$m365_observed_weeks))
  # The published concentration equals an independent recomputation.
  positive <- sort(base$total_m365_credits[base$total_m365_credits > 0],
                   decreasing = TRUE)
  expected <- sum(positive[seq_len(ceiling(0.10 * length(positive)))]) /
    sum(positive)
  reported <- env$concentration_summary$`Top decile`[
    env$concentration_summary$Product == "Microsoft 365 Copilot credits"]
  stopifnot(abs(reported - expected) < 1e-9,
            env$concentration_summary$People[
              env$concentration_summary$Product == "GitHub AI credits"] ==
              sum(base$total_github_credits > 0))
  # A narrower heavy-user cut that isolates a handful of people is withheld in
  # full, including the complementary bands, rather than published in part.
  narrowed <- base
  narrowed$IntensityPattern <- as.character(narrowed$IntensityPattern)
  narrowed$IntensityPattern[which(narrowed$IntensityPattern ==
                                    "Heavy, sustained")[1:3]] <- "Heavy, rare"
  stopifnot(nrow(env$publication_partition(narrowed, "IntensityPattern",
    c("total_m365_credits", "total_m365_sessions"))) == 0)
})
test("developer network measures are levels in distinct people, never weekly sums", {
  env <- load_github(stage_fixtures("developer-network"))
  stopifnot(setequal(env$NETWORK_METRICS,
              c("Internal_network_size", "External_network_size", "Strong_ties",
                "Diverse_ties", "Network_outside_organization")),
            all(env$NETWORK_METRICS %in% names(env$baseline)),
            all(env$NETWORK_METRICS %in% env$work_metrics))
  # Units are declared per measure, and a mixed request never claims one unit.
  stopifnot(env$metric_unit("Internal_network_size") == env$PEOPLE_UNIT,
            env$metric_unit("Collaboration_hours") == env$HOURS_UNIT,
            env$metric_unit(env$NETWORK_METRICS) == env$PEOPLE_UNIT,
            env$metric_unit(c("Collaboration_hours", "Strong_ties")) ==
              "See each panel for its unit",
            all(env$work_summary$Unit[env$work_summary$Metric %in%
                  unname(env$metric_labels[env$NETWORK_METRICS])] ==
                  env$PEOPLE_UNIT))
  # A network baseline is the mean of that person's weekly trailing-window
  # levels, so it must fall inside their observed weekly range. Summing the
  # weeks instead would push the value above the maximum.
  weekly <- env$baseline_panel
  for (m in env$NETWORK_METRICS) {
    lo <- tapply(weekly[[m]], weekly$PersonId, min)
    hi <- tapply(weekly[[m]], weekly$PersonId, max)
    value <- setNames(env$baseline[[m]], env$baseline$PersonId)
    ids <- names(value)
    stopifnot(!anyNA(value), all(value >= lo[ids] - 1e-9),
              all(value <= hi[ids] + 1e-9), all(value >= 0))
  }
  # Team medians follow the same team-size rule as the other team output.
  stopifnot(nrow(env$team_network) > 0,
            all(env$team_network$Developers >= env$MIN_GROUP_N),
            env$network_lead_team %in% as.character(env$team_network$Team),
            env$network_lead_value == max(env$team_network$Internal_network_size))
  page <- paste(readLines(file.path(utility,
    "github-copilot-developer-productivity-simulation.html"), warn = FALSE),
    collapse = "")
  stopifnot(grepl("Internal network size", page, fixed = TRUE),
            grepl("Network outside organisation", page, fixed = TRUE),
            grepl("trailing window", page, fixed = TRUE))
})
test("the consumption path reads five exports and the opt-out changes no retained measure", {
  dir <- file.path(stage_fixtures("super-panel-lean"), "_data")
  full <- super_helpers$build_copilot_super_panel(dir)
  lean <- super_helpers$build_copilot_super_panel(dir, include_github_breakdowns = FALSE)
  common <- intersect(names(full$panel), names(lean$panel))
  breakdown_elements <- c("github_feature_weekly", "github_language_feature_weekly",
                          "github_language_model_weekly", "github_model_feature_weekly")
  stopifnot(nrow(full$panel) == nrow(lean$panel),
            length(common) == ncol(lean$panel),
            ncol(full$panel) > ncol(lean$panel),
            isTRUE(all.equal(full$panel[common], lean$panel[common])),
            all(vapply(breakdown_elements, function(n) is.null(lean[[n]]), logical(1))),
            all(vapply(breakdown_elements, function(n) !is.null(full[[n]]), logical(1))),
            !is.null(lean$github_activity_weekly), !is.null(lean$m365_weekly),
            !is.null(lean$github_credits_weekly))
  # With the four breakdown exports absent the consumption path still builds an
  # identical panel, while the path that presents those drilldowns still fails.
  for (f in c("GitHubActivityBreakdownByFeatureMetrics.csv",
              "GitHubActivityBreakdownByLanguageFeatureMetrics.csv",
              "GitHubActivityBreakdownByLanguageModelMetrics.csv",
              "GitHubActivityBreakdownByModelFeatureMetrics.csv")) {
    unlink(file.path(dir, "github-query", f))
  }
  five <- super_helpers$build_copilot_super_panel(dir, include_github_breakdowns = FALSE)
  stopifnot(isTRUE(all.equal(five$panel, lean$panel)))
  expect_error(super_helpers$build_copilot_super_panel(dir), "cannot open")
  # The consumption report must actually take that path and stop carrying the
  # breakdown-derived columns it never presented.
  rmd <- paste(readLines(file.path(utility,
    "copilot-consumption-ways-of-working-simulation.Rmd")), collapse = "\n")
  stopifnot(grepl("include_github_breakdowns = FALSE", rmd, fixed = TRUE),
            !grepl("github_feature_usage_count", rmd, fixed = TRUE),
            !grepl("github_distinct_features", rmd, fixed = TRUE),
            !grepl("github_distinct_languages_feature", rmd, fixed = TRUE),
            !grepl("github_distinct_models_language", rmd, fixed = TRUE))
})
test("crosswalk rejects a shared historical key and an unbacked historical key", {
  mpath_for <- function(directory) file.path(directory, "_data", "consumption-query",
                                             "PersonM365CreditsMetrics.csv")
  shared <- stage_fixtures("crosswalk-shared-key")
  m <- read.csv(mpath_for(shared), check.names = FALSE, stringsAsFactors = FALSE)
  keys <- unique(m[, c("PersonId", "PeopleHistoricalId")])
  stopifnot(nrow(keys) > 1L)
  # Two different people now carry one PeopleHistoricalId. Counting only
  # PeopleHistoricalId per PersonId still sees exactly one each, so this passes
  # a one-directional check while the metadata join is no longer 1:1.
  m$PeopleHistoricalId[m$PersonId == keys$PersonId[2]] <- keys$PeopleHistoricalId[1]
  write.csv(m, mpath_for(shared), row.names = FALSE, na = "")
  expect_error(load_github(shared), "maps to more than one PersonId")
  unbacked <- stage_fixtures("crosswalk-unbacked-key")
  m <- read.csv(mpath_for(unbacked), check.names = FALSE, stringsAsFactors = FALSE)
  meta <- bundle[["consumption-query/PeopleMetaData.csv"]]
  orphan <- "synthetic-history-absent-from-metadata"
  stopifnot(!orphan %in% meta$PeopleHistoricalId)
  # Both cardinalities still hold; the key simply has no metadata row.
  m$PeopleHistoricalId[m$PersonId == keys$PersonId[1]] <- orphan
  write.csv(m, mpath_for(unbacked), row.names = FALSE, na = "")
  expect_error(load_github(unbacked), "absent from PeopleMetaData")
})
test("credit validity compares credit dates, not matching day counts", {
  directory <- stage_fixtures("credit-date-mismatch")
  before <- load_github(directory)
  candidates <- before$panel[before$panel$GH_activity_valid &
                               !is.na(before$panel$GH_billable_days) &
                               before$panel$GH_billable_days > 0L &
                               before$panel$GH_billable_days < 5L, ]
  stopifnot(nrow(candidates) > 0L)
  victim <- candidates$PersonId[1]
  week <- candidates$Week[1]
  activity <- before$gh_daily[before$gh_daily$PersonId == victim &
                                before$gh_daily$Week == week, ]
  billable <- as.character(activity$MetricDate[
    activity[["Code completions accepted"]] > 0 |
      activity[["User-initiated chat requests"]] > 0])
  quiet <- setdiff(as.character(activity$MetricDate), billable)
  stopifnot(length(billable) > 0L, length(quiet) > 0L)
  path <- file.path(directory, "_data", "consumption-query",
                    "PersonGitHubCreditsMetrics.csv")
  credits <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  moved <- which(credits$PersonId == victim & credits$MetricDate %in% billable)[1]
  stopifnot(!is.na(moved))
  # Move one credit row off a billable day onto an observed non-billable day in
  # the same week. The credit-day count and the billable-day count both stay
  # put, so a count comparison still reads 1 == 1 while a billable day has lost
  # its credit row and another date has gained one it should not have.
  credits$MetricDate[moved] <- quiet[1]
  write.csv(credits, path, row.names = FALSE, na = "")
  after <- load_github(directory)
  row_before <- before$panel[before$panel$PersonId == victim &
                               before$panel$Week == week, ]
  row_after <- after$panel[after$panel$PersonId == victim &
                             after$panel$Week == week, ]
  stopifnot(nrow(row_before) == 1L, nrow(row_after) == 1L,
            row_before$GH_credit_valid,
            identical(row_before$GH_credit_days, row_after$GH_credit_days),
            identical(row_before$GH_billable_days, row_after$GH_billable_days),
            !row_after$GH_credit_valid,
            row_after$GH_missing_credit_days == 1L,
            row_after$GH_unexpected_credit_days == 1L,
            is.na(row_after$GH_credits),
            row_after$GH_activity_valid, !is.na(row_after$GH_active_days))
})
