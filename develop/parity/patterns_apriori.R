# Paired apriori check on the IDENTICAL transactions exported from Python.
# Reads basket.csv (one-hot 0/1), converts to arules transactions, mines the same
# itemsets and rules with the daltoolbox pat_apriori (arules backend).
suppressMessages(devtools::load_all("c:/Git/dal/daltoolbox"))
suppressMessages(library(arules))

basket <- read.csv("c:/Git/dal/pydaltoolbox/develop/parity/basket.csv", check.names = FALSE)
m <- as.matrix(basket) == 1
storage.mode(m) <- "logical"
trans <- methods::as(m, "transactions")

fmt_set <- function(items) paste0("{", paste(sort(items), collapse = ","), "}")

cat("# frequent itemsets (supp>=0.4)\n")
pm <- pat_apriori(target = "frequent itemsets", supp = 0.4, minlen = 1, maxlen = 3)
pm <- fit(pm, trans)
its <- suppressWarnings(discover(pm, trans))
itdf <- as(its, "data.frame")
itdf <- itdf[order(nchar(gsub("[^,]", "", itdf$items)), itdf$items), ]
itemsets_ref <- vector("list", nrow(itdf))
for (i in seq_len(nrow(itdf))) {
  items <- sort(strsplit(gsub("[{}]", "", itdf$items[i]), ",")[[1]])
  cat(sprintf("R   %s  supp=%s\n", fmt_set(items), round(itdf$support[i], 3)))
  itemsets_ref[[i]] <- list(items = I(items), support = round(itdf$support[i], 6))
}

cat("# rules (supp>=0.4, conf>=0.6)\n")
pr <- pat_apriori(target = "rules", supp = 0.4, conf = 0.6, minlen = 2)
pr <- fit(pr, trans)
rules <- suppressWarnings(discover(pr, trans))
rdf <- as(rules, "data.frame")
rdf <- rdf[order(-rdf$support, -rdf$confidence), ]
rules_ref <- vector("list", nrow(rdf))
for (i in seq_len(nrow(rdf))) {
  lr <- strsplit(gsub("[{}]", "", rdf$rules[i]), " => ")[[1]]
  lhs_vec <- sort(strsplit(lr[1], ",")[[1]])
  rhs_vec <- sort(strsplit(lr[2], ",")[[1]])
  cat(sprintf("R   %s => %s  supp=%s conf=%s lift=%s\n", fmt_set(lhs_vec), fmt_set(rhs_vec),
              round(rdf$support[i], 3), round(rdf$confidence[i], 3), round(rdf$lift[i], 3)))
  rules_ref[[i]] <- list(
    lhs = I(lhs_vec),
    rhs = I(rhs_vec),
    support = round(rdf$support[i], 6),
    confidence = round(rdf$confidence[i], 6),
    lift = round(rdf$lift[i], 6)
  )
}

ref <- list(
  `_source` = "pydaltoolbox/develop/parity/patterns_apriori.R",
  `_note` = "R arules on the 5-transaction basket. Frequent itemsets+supports are identical; single-item-consequent rules match on support/confidence/lift. mlxtend additionally emits multi-item-consequent rules (documented structural property, asserted separately in the guard).",
  supp = 0.4,
  conf = 0.6,
  itemsets = itemsets_ref,
  rules = rules_ref
)
jsonlite::write_json(
  ref,
  "c:/Git/dal/pydaltoolbox/develop/parity/patterns_ref.json",
  auto_unbox = TRUE,
  pretty = TRUE,
  digits = 6
)
cat("WROTE patterns_ref.json\nDONE\n")
