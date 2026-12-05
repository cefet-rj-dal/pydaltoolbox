# Paired feature-selection check on the IDENTICAL rows exported from Python.
# For each selector the selected SET = names(transform(fit(fs, data), data)) minus the
# target. Compares against the Python `.selected` sets (featsel.py) on the same rows.
suppressMessages(devtools::load_all("c:/Git/dal/daltoolbox"))

diabetes <- read.csv("c:/Git/dal/pydaltoolbox/develop/parity/diabetes_full.csv", check.names = FALSE)
breast <- read.csv("c:/Git/dal/pydaltoolbox/develop/parity/breast_full.csv", check.names = FALSE)
breast$target <- as.factor(breast$target)

sel <- function(label, fs, data, target = NA) {
  out <- tryCatch({
    fitted <- fit(fs, data)
    kept <- names(transform(fitted, data))
    if (!is.na(target)) kept <- setdiff(kept, target)
    sort(kept)
  }, error = function(e) paste("ERR", conditionMessage(e)))
  cat(sprintf("R  %-22s -> %s\n", label, paste(out, collapse = ", ")))
  invisible(out)
}

cat("# diabetes (regression-style selectors)\n")
sel("corr(0.9)", feature_selection_corr(cutoff = 0.9), diabetes)
sel("lasso", feature_selection_lasso("target"), diabetes, "target")
fss_diabetes <- sel("fss", feature_selection_fss("target"), diabetes, "target")
stepwise_gauss_diabetes <- sel("stepwise(gauss)", feature_selection_stepwise("target", direction = "forward", family = stats::gaussian), diabetes, "target")

cat("# breast_cancer (classification selectors)\n")
sel("stepwise(fwd,binom)", feature_selection_stepwise("target", direction = "forward"), breast, "target")
relief_top10_breast <- sel("relief(top10)", feature_selection_relief("target", top = 10, m = 50, k = 10, seed = 1), breast, "target")
infogain_top10_breast <- sel("infogain(top10)", feature_selection_info_gain("target", top = 10), breast, "target")

ref <- list(
  `_source` = "pydaltoolbox/develop/parity/featsel.R",
  `_note` = "R-verified SELECTED FEATURE SETS. Deterministic selectors (corr/fss/relief/infogain/gaussian-stepwise) reproduce R exactly; lasso and binomial stepwise are penalty-/solver-sensitive and are checked loosely in the guard, not against this reference.",
  fss_diabetes = I(fss_diabetes),
  stepwise_gauss_diabetes = I(stepwise_gauss_diabetes),
  relief_top10_breast = I(relief_top10_breast),
  infogain_top10_breast = I(infogain_top10_breast)
)
jsonlite::write_json(
  ref,
  "c:/Git/dal/pydaltoolbox/develop/parity/feature_selection_ref.json",
  auto_unbox = TRUE,
  pretty = TRUE
)
cat("WROTE feature_selection_ref.json\nDONE\n")
