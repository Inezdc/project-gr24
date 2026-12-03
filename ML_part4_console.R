# =============================================================================
# LSABD group project - PG 24 - GSE80655 (post-mortem brain RNA-seq)
# PART 4: MACHINE LEARNING  -  CONSOLE VERSION
#
# Same analysis as ML_part4.R, but nothing is written to disk: figures appear in
# the RStudio Plots pane (use the arrows to flip through them), tables are printed
# in the console, and every result stays available as an R object, e.g.
#   out_A$res$metrics, out_B$ci, out_B$coef, out_B$repeats, ph_check$lrt
#
# Based on the ML section at the end of code_Andreas.R (donor-level split,
# PCA + ridge logistic regression). Extended with: several models (incl.
# logistic regression and models with fewer features), cross-validated
# tuning, more evaluation metrics, uncertainty estimates, feature-distribution
# checks and figures comparing the models.
#
# Two classification tasks use exactly the same pipeline:
#   Task A: predict BRAIN REGION (AnCg / DLPFC / nAcc), 3 classes, all samples.
#           Easy task (region dominates PC1) = sanity check of the pipeline.
#   Task B: predict DIAGNOSIS (Control vs Schizophrenia) in AnCg only, 2 classes.
#           Hard task: small effects, ~47 donors. Schizophrenia vs Control in
#           AnCg was chosen because it is the only diagnosis contrast with
#           differential-expression signal (limma-voom, FDR < 5%); Bipolar vs
#           Control had none and a first classifier on it was at chance level.
#           Two extra models use age, sex, brain pH and PMI (see 2.4), to test
#           whether the genes add information beyond these covariates.
#           (Set run_task_b <- FALSE below if you do not want this task.)
#
# Golden rule used everywhere: everything that is "learned" from data (gene
# filter, scaling, PCA, tuning, model fit) is learned on the TRAINING donors
# only. The test donors are only used for the final evaluation.
# =============================================================================


# ---- 0. Packages and settings ------------------------------------------------

# Install once if needed:
#   install.packages(c("glmnet", "ranger", "ggplot2"))
#   if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
#   BiocManager::install("edgeR")
required_pkgs <- c("glmnet", "ranger", "edgeR", "ggplot2")
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace,
                                      logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop("Please install these packages first: ", paste(missing_pkgs, collapse = ", "))
}
library(ggplot2)

# Folder with GSE80655_counts.csv and GSE80655_metadata.csv (change if needed)
data_dir <- "C:/Users/elien/master1/Group_project"

cfg <- list(
  seed          = 24,    # same seed as code_Andreas.R
  train_frac    = 0.75,  # fraction of DONORS used for training
  k_folds       = 5,     # donor-grouped cross-validation folds (tuning)
  lambda_rule   = "lambda.min",  # how lambda is picked from the CV curve
  n_pcs         = 20,    # number of principal components for the PCA model
  n_top_var     = 2000,  # number of high-variance genes for the random forest
  min_cpm       = 1,     # gene filter: CPM >= 1 ...
  min_samples   = 20,    # ... in at least 20 training samples (as in Part 1)
  n_trees       = 500,   # random forest trees
  n_boot        = 1000,  # bootstrap replicates (resampling test donors)
  n_repeats_A   = 0,     # extra random donor splits for task A (0 = skip)
  n_repeats_B   = 20     # extra random donor splits for task B (0 = skip)
)
run_task_b <- TRUE
run_ph_check <- TRUE   # extra analysis after Task B: is the random forest just a pH effect? (section 4b)
n_ph_splits  <- 40     # number of random donor splits used for that check

theme_set(theme_classic(base_size = 11))

# Ensembl ID -> gene symbol (org.Hs.eg.db). If the package is not installed, or an
# ID has no symbol, the Ensembl ID itself is kept, so the script also runs without it.
#   BiocManager::install("org.Hs.eg.db")
gene_symbols <- function(ids) {
  ids <- as.character(ids)
  if (!requireNamespace("org.Hs.eg.db", quietly = TRUE) ||
      !requireNamespace("AnnotationDbi", quietly = TRUE)) return(ids)
  sym <- suppressMessages(AnnotationDbi::mapIds(
    org.Hs.eg.db::org.Hs.eg.db, keys = sub("\\..*$", "", ids),   # drop version suffix
    keytype = "ENSEMBL", column = "SYMBOL", multiVals = "first"))
  sym <- unname(sym)
  ifelse(is.na(sym) | sym == "", ids, sym)
}

# One fixed colour per model, used in every figure
model_levels <- c("Majority class (baseline)",
                  "Ridge LR (all genes)",
                  "LASSO LR (sparse)",
                  "PCA(20) + ridge LR",
                  "Random forest (top-variance genes)",
                  "Covariates only (age, sex, pH, PMI)",
                  "Ridge LR + covariates")
model_colours <- c("grey60", "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
                   "#66a61e", "#1f78b4")
names(model_colours) <- model_levels


# ---- 1. Load and clean the data (identical to Part 1) -------------------------

counts   <- read.csv(file.path(data_dir, "GSE80655_counts.csv"))
metadata <- read.csv(file.path(data_dir, "GSE80655_metadata.csv"))

# donor_id is an identifier, not a number
metadata$donor_id <- as.character(metadata$donor_id)

# Sample columns of the count table must be in the same order as the metadata
stopifnot(identical(setdiff(names(counts), "gene_id"), metadata$description))

# Remove the 3 samples without brain pH (all from donor 4463), as in Part 1,
# so that the ML analysis uses exactly the same 278 samples as Parts 1-3
keep_ids <- metadata$description[!is.na(metadata$brain_pH)]
metadata <- metadata[metadata$description %in% keep_ids, ]

count_matrix <- as.matrix(counts[, metadata$description])
rownames(count_matrix) <- counts$gene_id
stopifnot(identical(colnames(count_matrix), metadata$description),
          all(is.finite(count_matrix)), all(count_matrix >= 0))

c(samples = ncol(count_matrix), genes = nrow(count_matrix),
  donors = length(unique(metadata$donor_id)))


# ---- 2. Helper functions ------------------------------------------------------

## 2.1 Split by DONOR -----------------------------------------------------------
# All samples of one donor go to the same set (otherwise the same person is in
# train and test = data leakage). Donors are sampled within each diagnosis
# group so that train and test keep the same diagnosis balance.
split_by_donor <- function(meta, train_frac, seed) {
  set.seed(seed)
  donors <- unique(meta[, c("donor_id", "diagnosis")])
  stopifnot(!anyDuplicated(donors$donor_id))   # one diagnosis per donor
  train_donors <- unlist(lapply(
    split(donors$donor_id, donors$diagnosis),
    function(ids) sample(ids, size = round(train_frac * length(ids)))
  ))
  meta$set <- ifelse(meta$donor_id %in% train_donors, "train", "test")
  meta
}

## 2.2 Donor-grouped cross-validation folds (used for tuning on the train set) ---
make_donor_folds <- function(donor_id, k, seed) {
  set.seed(seed)
  donors <- unique(donor_id)
  fold_of_donor <- sample(rep(seq_len(k), length.out = length(donors)))
  names(fold_of_donor) <- donors
  unname(fold_of_donor[donor_id])
}

## 2.3 Normalisation + gene filtering --------------------------------------------
# CPM uses each sample's own library size, so a test sample never depends on
# other samples. The gene filter is learned on the TRAIN samples only and does
# not use the labels. log2(CPM + 1) stabilises the variance.
preprocess_expression <- function(train_counts, test_counts, min_cpm, min_samples) {
  train_cpm <- edgeR::cpm(train_counts)
  test_cpm  <- edgeR::cpm(test_counts)
  keep <- rowSums(train_cpm >= min_cpm) >= min_samples
  train_x <- t(log2(train_cpm[keep, , drop = FALSE] + 1))   # rows = samples
  test_x  <- t(log2(test_cpm[keep, , drop = FALSE] + 1))
  # drop genes without any variation in the training samples
  has_var <- apply(train_x, 2, sd) > 0
  list(train_x = train_x[, has_var, drop = FALSE],
       test_x  = test_x[, has_var, drop = FALSE],
       genes_before = nrow(train_counts),
       genes_after  = sum(has_var))
}

## 2.4 Models ---------------------------------------------------------------------
# Every model constructor returns a list with
#   $predict(x)   -> matrix of class probabilities (rows = samples)
#   $n_features   -> number of input features the model uses
#   $coef         -> table with (standardised) coefficients, if available
#   $importance   -> named vector of variable importance, if available

# Penalised logistic regression (glmnet). alpha = 0: ridge (L2, keeps all
# genes); alpha = 1: LASSO (L1, sets most coefficients to exactly 0).
# lambda is tuned by donor-grouped cross-validation on the training set.
# rule = "lambda.min": lambda with the lowest cross-validated deviance.
# (The stricter "lambda.1se" rule collapses to an intercept-only model when
# there is hardly any signal, e.g. in Task B, which gives constant predictions.)
fit_penalised_lr <- function(x, y, foldid, alpha, seed, label, rule, penalty_factor = NULL) {
  family <- if (nlevels(y) == 2) "binomial" else "multinomial"
  set.seed(seed)
  if (is.null(penalty_factor)) penalty_factor <- rep(1, ncol(x))   # 0 = never penalised
  cv <- glmnet::cv.glmnet(x, y, family = family, alpha = alpha, foldid = foldid,
                          type.measure = "deviance", penalty.factor = penalty_factor)
  classes <- levels(y)

  predict_fun <- function(newx) {
    if (family == "binomial") {
      p <- as.numeric(predict(cv, newx = newx, s = rule, type = "response"))
      out <- cbind(1 - p, p)
    } else {
      out <- predict(cv, newx = newx, s = rule, type = "response")[, , 1]
    }
    colnames(out) <- classes
    out
  }

  # Coefficients per class. Standardised coefficient = coefficient x SD of the
  # feature in the training data, so genes (or PCs) can be compared fairly.
  co <- coef(cv, s = rule)
  if (family == "binomial") {            # coefficients describe class 2 vs class 1
    co <- list(co)
    names(co) <- classes[2]
  }
  sd_x <- apply(x, 2, sd)
  coef_table <- do.call(rbind, lapply(names(co), function(cl) {
    v <- as.matrix(co[[cl]])[-1, 1]      # drop the intercept
    data.frame(model = label, class = cl, feature = names(v), coef = v,
               std_coef = v * sd_x[names(v)], row.names = NULL,
               stringsAsFactors = FALSE)
  }))
  n_selected <- length(unique(coef_table$feature[coef_table$coef != 0]))

  list(predict = predict_fun, n_features = n_selected, coef = coef_table,
       importance = NULL, cv = cv)
}

# PCA (fitted on the training samples only) followed by a ridge LR on the PCs
fit_pca_lr <- function(x, y, foldid, n_pcs, seed, label, rule) {
  pca <- prcomp(x, center = TRUE, scale. = FALSE,
                rank. = min(n_pcs, nrow(x) - 1))
  lr <- fit_penalised_lr(pca$x, y, foldid, alpha = 0, seed, label, rule)
  list(predict = function(newx) lr$predict(predict(pca, newdata = newx)),
       n_features = ncol(pca$x), coef = lr$coef, importance = NULL,
       pca = pca, cv = lr$cv)
}

# Random forest on the n_top genes with the highest variance in the training set
fit_random_forest <- function(x, y, n_top, n_trees, seed, with_importance = TRUE) {
  top <- names(sort(apply(x, 2, var), decreasing = TRUE))[seq_len(min(n_top, ncol(x)))]
  df <- data.frame(y = y, x[, top, drop = FALSE], check.names = FALSE)
  rf <- ranger::ranger(dependent.variable.name = "y", data = df,
                       num.trees = n_trees, probability = TRUE, seed = seed,
                       importance = if (with_importance) "permutation" else "none")
  classes <- levels(y)
  list(predict = function(newx) {
         p <- predict(rf, data = as.data.frame(newx[, top, drop = FALSE]))$predictions
         p[, classes, drop = FALSE]
       },
       n_features = length(top), coef = NULL,
       importance = if (with_importance) rf$variable.importance else NULL)
}

# Covariates (age, sex, brain pH, PMI) as a numeric matrix; sex: M = 1, F = 0
make_covariates <- function(meta) {
  cbind(age = meta$age, sexM = as.numeric(meta$sex == "M"),
        PMI = meta$PMI, brain_pH = meta$brain_pH)
}

# Plain (unpenalised) logistic regression on the 4 covariates only: a model with
# very few features. Shows how much of the class can be predicted WITHOUT genes.
fit_covariate_lr <- function(cov_train, y, label) {
  stopifnot(nlevels(y) == 2)
  fit <- glm(y ~ ., data = data.frame(y = y, cov_train), family = binomial)
  sd_x <- apply(cov_train, 2, sd)
  b <- coef(fit)[-1]
  list(predict = function(newx) {
         p <- as.numeric(predict(fit, newdata = as.data.frame(newx), type = "response"))
         out <- cbind(1 - p, p); colnames(out) <- levels(y); out
       },
       n_features = length(b), importance = NULL,
       coef = data.frame(model = label, class = levels(y)[2], feature = names(b),
                         coef = as.numeric(b), std_coef = as.numeric(b) * sd_x[names(b)],
                         row.names = NULL, stringsAsFactors = FALSE))
}

# Baseline: always predict the class frequencies of the training set
make_baseline <- function(y_train) {
  prior <- as.numeric(prop.table(table(y_train)))
  names(prior) <- levels(y_train)
  list(predict = function(newx) matrix(prior, nrow = nrow(newx), ncol = length(prior),
                                       byrow = TRUE, dimnames = list(NULL, names(prior))),
       n_features = 0, coef = NULL, importance = NULL)
}

## 2.5 Metrics ----------------------------------------------------------------------
# AUC for one class vs the rest (Mann-Whitney formulation, handles ties)
auc_binary <- function(score, positive) {
  n1 <- sum(positive); n0 <- sum(!positive)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- rank(score)
  (sum(r[positive]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Accuracy, balanced accuracy, macro-F1, macro one-vs-rest AUC, log-loss
class_metrics <- function(truth, prob) {
  lev <- colnames(prob)
  truth <- factor(truth, levels = lev)
  pred <- factor(lev[max.col(prob, ties.method = "first")], levels = lev)
  cm <- table(truth, pred)
  recall    <- diag(cm) / rowSums(cm)
  precision <- diag(cm) / colSums(cm)
  f1 <- ifelse(is.finite(precision) & (precision + recall) > 0,
               2 * precision * recall / (precision + recall), 0)
  f1[is.na(recall)] <- NA                 # class absent from this (bootstrap) sample
  auc <- vapply(lev, function(l) auc_binary(prob[, l], truth == l), numeric(1))
  p_true <- prob[cbind(seq_along(truth), as.integer(truth))]
  c(accuracy          = mean(pred == truth),
    balanced_accuracy = mean(recall, na.rm = TRUE),
    macro_f1          = mean(f1, na.rm = TRUE),
    auc               = mean(auc, na.rm = TRUE),
    log_loss          = -mean(log(pmax(p_true, 1e-15))))
}

# 95% bootstrap interval, resampling whole TEST DONORS (samples of one donor
# are not independent, so we do not resample single samples)
bootstrap_ci <- function(truth, prob, donor, n_boot, seed) {
  set.seed(seed)
  donors <- unique(donor)
  idx_by_donor <- split(seq_along(donor), donor)
  boots <- t(replicate(n_boot, {
    i <- unlist(idx_by_donor[sample(donors, replace = TRUE)], use.names = FALSE)
    class_metrics(truth[i], prob[i, , drop = FALSE])
  }))
  t(apply(boots, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE))
}

# ROC curve points for one class vs the rest
roc_points <- function(score, positive) {
  o <- order(score, decreasing = TRUE)
  tp <- cumsum(positive[o]); fp <- cumsum(!positive[o])
  last_of_tie <- c(diff(score[o]) != 0, TRUE)
  data.frame(fpr = c(0, fp[last_of_tie] / sum(!positive)),
             tpr = c(0, tp[last_of_tie] / sum(positive)))
}


## 2.6 One complete train/test run --------------------------------------------------
# meta must contain: description, donor_id, diagnosis and the outcome factor y.
run_split <- function(meta, count_matrix, cfg, seed, with_importance = TRUE,
                      with_covariates = FALSE) {
  meta <- split_by_donor(meta, cfg$train_frac, seed)
  train_meta <- meta[meta$set == "train", ]
  test_meta  <- meta[meta$set == "test", ]
  stopifnot(length(intersect(train_meta$donor_id, test_meta$donor_id)) == 0)

  # Gene filter threshold: 20 samples, but never more than the size of the
  # smallest training class (Task B has only ~18 training samples per class)
  min_samples <- min(cfg$min_samples, min(table(train_meta$y)))
  pre <- preprocess_expression(count_matrix[, train_meta$description, drop = FALSE],
                               count_matrix[, test_meta$description, drop = FALSE],
                               cfg$min_cpm, min_samples)
  foldid <- make_donor_folds(train_meta$donor_id, cfg$k_folds, seed)

  models <- list(
    "Majority class (baseline)" = make_baseline(train_meta$y),
    "Ridge LR (all genes)" = fit_penalised_lr(pre$train_x, train_meta$y, foldid,
                                              alpha = 0, seed, "Ridge LR (all genes)", cfg$lambda_rule),
    "LASSO LR (sparse)" = fit_penalised_lr(pre$train_x, train_meta$y, foldid,
                                           alpha = 1, seed, "LASSO LR (sparse)", cfg$lambda_rule),
    "PCA(20) + ridge LR" = fit_pca_lr(pre$train_x, train_meta$y, foldid,
                                      cfg$n_pcs, seed, "PCA(20) + ridge LR", cfg$lambda_rule),
    "Random forest (top-variance genes)" = fit_random_forest(
      pre$train_x, train_meta$y, cfg$n_top_var, cfg$n_trees, seed, with_importance)
  )

  # Optional covariate models (binary tasks only)
  test_x <- pre$test_x
  if (with_covariates) {
    cov_train <- make_covariates(train_meta)
    cov_test  <- make_covariates(test_meta)
    lab_cov <- "Covariates only (age, sex, pH, PMI)"
    lab_comb <- "Ridge LR + covariates"
    models[[lab_cov]] <- fit_covariate_lr(cov_train, train_meta$y, lab_cov)
    # genes + covariates: covariates are NOT penalised (penalty.factor = 0), so
    # the genes are evaluated on top of them
    comb <- fit_penalised_lr(cbind(pre$train_x, cov_train), train_meta$y, foldid,
                             alpha = 0, seed, lab_comb, cfg$lambda_rule,
                             penalty_factor = c(rep(1, ncol(pre$train_x)), rep(0, ncol(cov_train))))
    models[[lab_comb]] <- comb
  }
  probs <- lapply(names(models), function(nm) {
    if (nm == "Ridge LR + covariates") {
      models[[nm]]$predict(cbind(test_x, cov_test))
    } else if (nm == "Covariates only (age, sex, pH, PMI)") {
      models[[nm]]$predict(cov_test)
    } else models[[nm]]$predict(test_x)
  })
  names(probs) <- names(models)
  metrics <- do.call(rbind, lapply(names(models), function(nm) {
    data.frame(model = nm, t(class_metrics(test_meta$y, probs[[nm]])),
               n_features = models[[nm]]$n_features, row.names = NULL)
  }))
  list(train_meta = train_meta, test_meta = test_meta, pre = pre,
       models = models, probs = probs, metrics = metrics,
       min_samples = min_samples, seed = seed)
}


## 2.7 Figures ----------------------------------------------------------------------
# Console version: the figure is only shown (Plots pane), not saved. The title says
# which figure it is; width/height are kept so calls are the same as in ML_part4.R.
save_plot <- function(p, task_id, name, width = 7, height = 4.5) {
  print(p + labs(title = paste(task_id, "-", name)))
}

# Distribution of the (log2 CPM) features in the training and test samples
plot_feature_distributions <- function(res, task_id, seed) {
  set.seed(seed)
  tr <- res$pre$train_x; te <- res$pre$test_x
  genes <- sample(colnames(tr), min(1000, ncol(tr)))   # 1000 random genes for speed
  long <- rbind(
    data.frame(sample = rep(rownames(tr), each = length(genes)), set = "Train",
               value = as.vector(t(tr[, genes]))),
    data.frame(sample = rep(rownames(te), each = length(genes)), set = "Test",
               value = as.vector(t(te[, genes])))
  )
  p1 <- ggplot(long, aes(x = value, group = sample, colour = set)) +
    geom_density(linewidth = 0.2, alpha = 0.5, key_glyph = "path") +
    scale_colour_manual(values = c(Train = "steelblue", Test = "firebrick")) +
    labs(x = "log2(CPM + 1)", y = "Density", colour = "Set",
         caption = "One line per sample (1000 random genes).") +
    guides(colour = guide_legend(override.aes = list(linewidth = 1)))
  save_plot(p1, task_id, "fig1_feature_distributions_per_sample")

  gene_stats <- data.frame(mean = colMeans(tr), sd = apply(tr, 2, sd))
  p2 <- ggplot(gene_stats, aes(x = mean, y = sd)) +
    geom_point(alpha = 0.15, size = 0.6) +
    labs(x = "Mean log2(CPM + 1) per gene (training samples)",
         y = "SD per gene (training samples)")
  save_plot(p2, task_id, "fig2_mean_sd_per_gene")

  summary_tab <- data.frame(
    genes_kept            = ncol(tr),
    median_gene_mean      = median(gene_stats$mean),
    median_gene_sd        = median(gene_stats$sd),
    share_zero_values_pct = 100 * mean(tr == 0),
    max_value             = max(tr)
  )
  print(round(summary_tab, 2))
  summary_tab
}

plot_model_comparison <- function(metrics, ci, task_id) {
  keep <- c("accuracy", "balanced_accuracy", "macro_f1", "auc")
  long <- merge(
    reshape(metrics[, c("model", keep)], direction = "long", varying = keep,
            v.names = "value", timevar = "metric", times = keep, idvar = "model"),
    ci, by = c("model", "metric"))
  long$model <- factor(long$model, levels = rev(model_levels))
  long$metric <- factor(long$metric, levels = keep,
                        labels = c("Accuracy", "Balanced accuracy", "Macro F1", "AUC (one-vs-rest)"))
  p <- ggplot(long, aes(x = value, y = model, colour = model)) +
    geom_errorbar(aes(xmin = lower, xmax = upper), orientation = "y", width = 0.25) +
    geom_point(size = 2) +
    facet_wrap(~ metric, nrow = 1) +
    scale_colour_manual(values = model_colours, guide = "none") +
    coord_cartesian(xlim = c(0, 1)) +
    labs(x = "Test-set value (point) and 95% bootstrap interval over test donors", y = NULL)
  save_plot(p, task_id, "fig3_model_comparison", width = 11, height = 3.5)
}

plot_confusion <- function(pred_df, task_id) {
  cm <- as.data.frame(table(model = pred_df$model, actual = pred_df$truth,
                            predicted = pred_df$predicted))
  cm$model <- factor(cm$model, levels = model_levels)
  lev <- levels(pred_df$truth)
  p <- ggplot(cm, aes(x = predicted, y = actual, fill = Freq)) +
    geom_tile(colour = "grey85") +
    geom_text(aes(label = Freq), size = 4) +
    facet_wrap(~ model, nrow = 2) +
    scale_fill_gradient(low = "white", high = "steelblue", guide = "none") +
    scale_y_discrete(limits = rev(lev)) +
    coord_equal() +
    labs(x = "Predicted class", y = "Actual class")
  save_plot(p, task_id, "fig4_confusion_matrices", width = 9, height = 6)
}

plot_roc <- function(res, task_id) {
  truth <- res$test_meta$y
  lev <- levels(truth)
  classes_to_plot <- if (length(lev) == 2) lev[2] else lev   # binary: positive class only
  roc_df <- do.call(rbind, lapply(names(res$probs), function(nm) {
    do.call(rbind, lapply(classes_to_plot, function(cl) {
      d <- roc_points(res$probs[[nm]][, cl], truth == cl)
      d$model <- nm; d$class <- cl; d
    }))
  }))
  roc_df$model <- factor(roc_df$model, levels = model_levels)
  p <- ggplot(roc_df, aes(x = fpr, y = tpr, colour = model)) +
    geom_abline(linetype = "dashed", colour = "grey70") +
    geom_path(linewidth = 0.7) +
    facet_wrap(~ class) +
    scale_colour_manual(values = model_colours) +
    coord_equal() +
    labs(x = "False positive rate", y = "True positive rate", colour = NULL,
         caption = if (length(lev) == 2) paste("Positive class:", lev[2]) else
           "One-vs-rest ROC curve for each class")
  save_plot(p, task_id, "fig5_roc_curves", width = 9, height = 4.5)
}

# Top genes ranked by standardised coefficient (ridge and LASSO)
plot_top_coefficients <- function(coef_df, task_id, n = 10) {
  coef_df <- coef_df[coef_df$coef != 0 & coef_df$model %in% c("Ridge LR (all genes)", "LASSO LR (sparse)"), ]
  if (nrow(coef_df) == 0) return(invisible(NULL))
  top <- do.call(rbind, lapply(split(coef_df, list(coef_df$model, coef_df$class), drop = TRUE),
                               function(d) head(d[order(-abs(d$std_coef)), ], n)))
  # unique key per bar so that bars can be ordered within each facet
  top$key <- paste(top$feature, top$model, top$class, sep = "__")
  top$key <- factor(top$key, levels = top$key[order(top$std_coef)])
  top$label <- gene_symbols(top$feature)
  labels_of_key <- setNames(top$label, as.character(top$key))
  p <- ggplot(top, aes(x = std_coef, y = key, fill = std_coef > 0)) +
    geom_col() +
    facet_wrap(model ~ class, scales = "free") +
    scale_y_discrete(labels = function(x) labels_of_key[x]) +
    scale_fill_manual(values = c("TRUE" = "firebrick", "FALSE" = "steelblue"), guide = "none") +
    labs(x = "Standardised coefficient (coefficient x SD of the gene)", y = "Gene (symbol; Ensembl ID if none)")
  save_plot(p, task_id, "fig6_top_coefficients", width = 11, height = 7)
}

plot_rf_importance <- function(importance, task_id, n = 15) {
  d <- data.frame(gene = names(importance), importance = importance)
  d <- head(d[order(-d$importance), ], n)
  d$gene <- factor(make.unique(gene_symbols(d$gene)), levels = rev(make.unique(gene_symbols(d$gene))))
  p <- ggplot(d, aes(x = importance, y = gene)) +
    geom_col(fill = model_colours[["Random forest (top-variance genes)"]]) +
    labs(x = "Permutation importance", y = "Gene (symbol; Ensembl ID if none)")
  save_plot(p, task_id, "fig7_rf_importance", width = 6, height = 5)
}

plot_repeats <- function(rep_df, task_id) {
  keep <- c("balanced_accuracy", "auc")
  long <- reshape(rep_df[, c("model", "seed", keep)], direction = "long", varying = keep,
                  v.names = "value", timevar = "metric", times = keep, idvar = c("model", "seed"))
  long$model <- factor(long$model, levels = rev(model_levels))
  long$metric <- factor(long$metric, levels = keep, labels = c("Balanced accuracy", "AUC"))
  p <- ggplot(long, aes(x = value, y = model, colour = model)) +
    geom_boxplot(outlier.shape = NA, width = 0.5) +
    geom_jitter(height = 0.12, alpha = 0.5, size = 1) +
    facet_wrap(~ metric) +
    scale_colour_manual(values = model_colours, guide = "none") +
    labs(x = "Test-set value over repeated random donor splits", y = NULL)
  save_plot(p, task_id, "fig8_repeated_splits", width = 9, height = 4)
}


## 2.8 Run a full task ----------------------------------------------------------------
run_task <- function(task_id, meta, count_matrix, cfg, n_repeats, with_covariates = FALSE) {
  message("\n==== ", task_id, " ====")
  res <- run_split(meta, count_matrix, cfg, cfg$seed, with_covariates = with_covariates)

  # Check the split
  cat("\nDonors per set and overlap:\n")
  print(c(train_donors = length(unique(res$train_meta$donor_id)),
          test_donors  = length(unique(res$test_meta$donor_id)),
          donor_overlap = length(intersect(res$train_meta$donor_id, res$test_meta$donor_id))))
  cat("\nSamples per set and class:\n")
  print(table(set = c(res$train_meta$set, res$test_meta$set),
              class = c(as.character(res$train_meta$y), as.character(res$test_meta$y))))
  cat("\nGenes before / after the filter (training samples, min_samples =",
      res$min_samples, "):", res$pre$genes_before, "/", res$pre$genes_after, "\n")

  # Feature distributions (rubric: 'feature value distributions are evaluated')
  feat_summary <- plot_feature_distributions(res, task_id, cfg$seed)

  # Test-set metrics with bootstrap intervals
  ci <- do.call(rbind, lapply(names(res$probs), function(nm) {
    b <- bootstrap_ci(res$test_meta$y, res$probs[[nm]], res$test_meta$donor_id,
                      cfg$n_boot, cfg$seed)
    data.frame(model = nm, metric = rownames(b), lower = b[, 1], upper = b[, 2],
               row.names = NULL)
  }))
  cat("\nTest-set performance:\n")
  print(cbind(res$metrics[, 1, drop = FALSE], round(res$metrics[, -1], 3)), row.names = FALSE)
  cat("\n95% bootstrap intervals over test donors (", cfg$n_boot, " resamples):\n", sep = "")
  metric_cols <- setdiff(names(res$metrics), c("model", "n_features"))
  est <- do.call(rbind, lapply(metric_cols, function(mc)
    data.frame(model = res$metrics$model, metric = mc, estimate = res$metrics[[mc]])))
  ci_txt <- merge(ci, est, by = c("model", "metric"))
  ci_txt$text <- sprintf("%.2f [%.2f, %.2f]", ci_txt$estimate, ci_txt$lower, ci_txt$upper)
  ci_wide <- reshape(ci_txt[, c("model", "metric", "text")], direction = "wide",
                     idvar = "model", timevar = "metric")
  names(ci_wide) <- sub("^text\\.", "", names(ci_wide))
  ci_wide <- ci_wide[order(match(ci_wide$model, model_levels)), c("model", metric_cols)]
  print(ci_wide, row.names = FALSE)
  plot_model_comparison(res$metrics, ci, task_id)

  # Predictions, confusion matrices, misclassified samples
  pred_df <- do.call(rbind, lapply(names(res$probs), function(nm) {
    p <- res$probs[[nm]]
    data.frame(model = nm, description = res$test_meta$description,
               donor_id = res$test_meta$donor_id, truth = res$test_meta$y,
               predicted = factor(colnames(p)[max.col(p, ties.method = "first")],
                                  levels = levels(res$test_meta$y)),
               row.names = NULL)
  }))
  cat("\nMisclassified test samples per model:\n")
  print(table(pred_df$model[pred_df$truth != pred_df$predicted]))
  plot_confusion(pred_df, task_id)
  plot_roc(res, task_id)

  # Inspect the fitted parameters
  coef_df <- do.call(rbind, lapply(res$models, function(m) m$coef))
  coef_df$symbol <- gene_symbols(coef_df$feature)   # covariates keep their own name
  cat("\nNumber of genes with a non-zero coefficient (ridge keeps all genes):\n")
  print(sapply(res$models, function(m) m$n_features))
  cat("\nSelected lambda (rule:", cfg$lambda_rule, "):\n")
  print(sapply(res$models[c("Ridge LR (all genes)", "LASSO LR (sparse)", "PCA(20) + ridge LR")],
               function(m) signif(m$cv[[cfg$lambda_rule]], 3)))
  # Share of training variance captured by the PCs used in the PCA model
  pca_fit <- res$models[["PCA(20) + ridge LR"]]$pca
  cat("\nVariance explained by the retained PCs (training samples): ",
      round(100 * sum(pca_fit$sdev[seq_len(ncol(pca_fit$x))]^2) / sum(pca_fit$sdev^2), 1),
      "%\n", sep = "")
  cat("\nTop genes per model and class (standardised coefficient = coefficient x SD):\n")
  top_tab <- coef_df[coef_df$coef != 0 & coef_df$model %in% c("Ridge LR (all genes)", "LASSO LR (sparse)"), ]
  top_tab <- do.call(rbind, lapply(split(top_tab, list(top_tab$model, top_tab$class), drop = TRUE),
                                   function(d) head(d[order(-abs(d$std_coef)), ], 10)))
  print(transform(top_tab[, c("model", "class", "symbol", "feature", "coef", "std_coef")],
                  coef = sprintf("%.3g", coef), std_coef = sprintf("%.3g", std_coef)),
        row.names = FALSE, right = TRUE)
  plot_top_coefficients(coef_df, task_id)
  imp <- res$models[["Random forest (top-variance genes)"]]$importance
  rf_imp <- data.frame(gene = names(imp), symbol = gene_symbols(names(imp)),
                       importance = imp)[order(-imp), ]
  rownames(rf_imp) <- NULL
  cat("\nTop 15 genes by random-forest permutation importance:\n")
  print(head(rf_imp, 15), row.names = FALSE)
  plot_rf_importance(imp, task_id)

  # Repeated random donor splits: how much does the result depend on the split?
  rep_df <- NULL
  if (n_repeats > 0) {
    message("Repeating the pipeline on ", n_repeats, " random donor splits ...")
    rep_df <- do.call(rbind, lapply(seq_len(n_repeats), function(i) {
      r <- run_split(meta, count_matrix, cfg, seed = 1000 + i, with_importance = FALSE,
                     with_covariates = with_covariates)
      cbind(seed = 1000 + i, r$metrics)
    }))
    cat("\nMean (SD) over repeated splits:\n")
    print(aggregate(cbind(balanced_accuracy, auc) ~ model, data = rep_df,
                    FUN = function(v) sprintf("%.2f (%.2f)", mean(v), sd(v))))
    plot_repeats(rep_df, task_id)
  }
  invisible(list(res = res, ci = ci, predictions = pred_df, coef = coef_df,
                 rf_importance = rf_imp, repeats = rep_df))
}


# ---- 3. Task A: predict brain region (3 classes, all 278 samples) -------------------

meta_A <- metadata
meta_A$y <- factor(meta_A$brain_region, levels = c("AnCg", "DLPFC", "nAcc"))
out_A <- run_task("taskA_region", meta_A, count_matrix, cfg, cfg$n_repeats_A)


# ---- 4. Task B: predict diagnosis, Schizophrenia vs Control, AnCg only ---------------

if (run_task_b) {
  # One sample per donor (AnCg only). Change the diagnosis here to test another contrast.
  meta_B <- subset(metadata, brain_region == "AnCg" &
                     diagnosis %in% c("Control", "Schizophrenia"))
  meta_B$y <- factor(meta_B$diagnosis, levels = c("Control", "Schizophrenia"))
  stopifnot(!anyDuplicated(meta_B$donor_id))
  out_B <- run_task("taskB_SZ_vs_Control_AnCg", meta_B, count_matrix, cfg,
                    cfg$n_repeats_B, with_covariates = TRUE)
}


# ---- 4b. Is the random forest's edge just a brain-pH (or age/PMI/sex) effect? --------
# Task B only. Three checks, all on test donors that were NOT used for training:
#  (1) Correlate the random forest's predicted probability of schizophrenia with
#      pH, age, PMI and sex (Spearman). A strong correlation with pH means the forest
#      mostly "sees" pH through the genes.
#  (2) Run the forest on genes from which the covariates were removed (residuals of
#      a linear model log2CPM ~ age + sex + PMI + pH, fitted on the TRAINING samples
#      and applied with the same coefficients to the test samples). If the AUC
#      drops to ~0.5, the signal was covariate-driven.
#  (3) Likelihood-ratio test on the test donors: does the forest's probability
#      (as logit) add information to a logistic regression with pH + age (+ sex, PMI)?
# Each check is repeated over n_ph_splits random donor splits; the test donors of
# all splits are pooled per donor (mean probability over the splits in which the
# donor was a test donor) so that every donor counts once in the correlations.

residualise_genes <- function(train_x, test_x, cov_train, cov_test) {
  design_train <- cbind(1, cov_train)
  design_test  <- cbind(1, cov_test)
  beta <- lm.fit(design_train, train_x)$coefficients     # one column per gene
  list(train_x = train_x - design_train %*% beta,
       test_x  = test_x  - design_test  %*% beta)
}

if (run_task_b && run_ph_check) {
  message("pH check: ", n_ph_splits, " random donor splits ...")
  ph_seeds <- 2000 + seq_len(n_ph_splits)
  per_split <- lapply(ph_seeds, function(sd) {
    m <- split_by_donor(meta_B, cfg$train_frac, sd)
    tr <- m[m$set == "train", ]; te <- m[m$set == "test", ]
    pre <- preprocess_expression(count_matrix[, tr$description, drop = FALSE],
                                 count_matrix[, te$description, drop = FALSE],
                                 cfg$min_cpm, min(cfg$min_samples, min(table(tr$y))))
    cov_tr <- make_covariates(tr); cov_te <- make_covariates(te)
    rf_raw <- fit_random_forest(pre$train_x, tr$y, cfg$n_top_var, cfg$n_trees, sd,
                                with_importance = FALSE)
    adj <- residualise_genes(pre$train_x, pre$test_x, cov_tr, cov_te)
    rf_adj <- fit_random_forest(adj$train_x, tr$y, cfg$n_top_var, cfg$n_trees, sd,
                                with_importance = FALSE)
    cov_fit <- fit_covariate_lr(cov_tr, tr$y, "cov")
    p_raw <- rf_raw$predict(pre$test_x)[, "Schizophrenia"]
    p_adj <- rf_adj$predict(adj$test_x)[, "Schizophrenia"]
    p_cov <- cov_fit$predict(cov_te)[, "Schizophrenia"]
    pos <- te$y == "Schizophrenia"
    list(auc = data.frame(seed = sd,
                          RF_raw = auc_binary(p_raw, pos),
                          RF_covariate_adjusted = auc_binary(p_adj, pos),
                          Covariates_only = auc_binary(p_cov, pos),
                          cor_RF_pH = suppressWarnings(cor(p_raw, te$brain_pH, method = "spearman")),
                          cor_RFadj_pH = suppressWarnings(cor(p_adj, te$brain_pH, method = "spearman"))),
         pred = data.frame(seed = sd, donor_id = te$donor_id, y = as.character(te$y),
                           p_rf = p_raw, p_rf_adj = p_adj, p_cov = p_cov))
  })
  ph_auc  <- do.call(rbind, lapply(per_split, `[[`, "auc"))
  ph_pred <- do.call(rbind, lapply(per_split, `[[`, "pred"))

  # one row per donor: mean out-of-split probability over the splits where it was in the test set
  donor_p <- aggregate(cbind(p_rf, p_rf_adj, p_cov) ~ donor_id + y, data = ph_pred, FUN = mean)
  donor_p$n_splits <- as.numeric(table(ph_pred$donor_id)[donor_p$donor_id])
  donor_p <- merge(donor_p, unique(meta_B[, c("donor_id", "age", "sex", "PMI", "brain_pH")]),
                   by = "donor_id")
  donor_p$sexM <- as.numeric(donor_p$sex == "M")

  # (1) correlations of the forest's probability with the covariates (per donor)
  cor_tab <- do.call(rbind, lapply(c("p_rf", "p_rf_adj"), function(pc) {
    do.call(rbind, lapply(c("brain_pH", "age", "PMI", "sexM"), function(v) {
      ct <- suppressWarnings(cor.test(donor_p[[pc]], donor_p[[v]], method = "spearman"))
      data.frame(probability = pc, covariate = v, spearman_rho = unname(ct$estimate),
                 p_value = ct$p.value, n_donors = nrow(donor_p))
    }))
  }))
  cor_tab$probability <- c(p_rf = "Random forest (raw genes)",
                           p_rf_adj = "Random forest (covariate-adjusted genes)")[cor_tab$probability]
  cat("\n--- pH check (1): Spearman correlation of P(schizophrenia) with covariates, ",
      nrow(donor_p), " donors ---\n", sep = "")
  print(cor_tab, row.names = FALSE, digits = 3)

  # (2) AUC across splits: raw forest vs covariate-adjusted forest vs covariates only
  cat("\n--- pH check (2): test AUC over ", n_ph_splits, " random splits, mean (SD) ---\n", sep = "")
  for (nm in c("RF_raw", "RF_covariate_adjusted", "Covariates_only"))
    cat(sprintf("%-24s %.2f (%.2f)\n", nm, mean(ph_auc[[nm]], na.rm = TRUE), sd(ph_auc[[nm]], na.rm = TRUE)))
  cat(sprintf("Mean Spearman(RF prob, pH) per split: raw %.2f, adjusted %.2f\n",
              mean(ph_auc$cor_RF_pH, na.rm = TRUE), mean(ph_auc$cor_RFadj_pH, na.rm = TRUE)))

  # AUC on the pooled per-donor probabilities
  pos <- donor_p$y == "Schizophrenia"
  pooled <- data.frame(model = c("RF (raw genes)", "RF (covariate-adjusted genes)", "Covariates only"),
                       auc_pooled_donors = c(auc_binary(donor_p$p_rf, pos),
                                             auc_binary(donor_p$p_rf_adj, pos),
                                             auc_binary(donor_p$p_cov, pos)))
  cat("\nAUC of the per-donor mean probabilities (", nrow(donor_p), " donors):\n", sep = "")
  print(pooled, row.names = FALSE, digits = 3)

  # (3) does the forest add information beyond the covariates? (likelihood-ratio tests)
  logit <- function(p) { p <- pmin(pmax(p, 1e-4), 1 - 1e-4); log(p / (1 - p)) }
  donor_p$z_rf <- logit(donor_p$p_rf); donor_p$z_rf_adj <- logit(donor_p$p_rf_adj)
  donor_p$ysz <- as.numeric(pos)
  lrt <- function(base, extra) {
    f0 <- glm(reformulate(base, "ysz"), data = donor_p, family = binomial)
    f1 <- glm(reformulate(c(base, extra), "ysz"), data = donor_p, family = binomial)
    data.frame(base_model = paste(base, collapse = " + "), added = extra,
               coef_added = unname(coef(f1)[extra]),
               LRT_p = pchisq(2 * (as.numeric(logLik(f1)) - as.numeric(logLik(f0))), 1, lower.tail = FALSE))
  }
  lrt_tab <- rbind(lrt(c("brain_pH"), "z_rf"), lrt(c("brain_pH", "age"), "z_rf"),
                   lrt(c("brain_pH", "age", "sexM", "PMI"), "z_rf"),
                   lrt(c("brain_pH", "age", "sexM", "PMI"), "z_rf_adj"))
  cat("\n--- pH check (3): does the forest add information beyond the covariates? ---\n")
  print(lrt_tab, row.names = FALSE, digits = 3)

  # Figure: RF probability vs brain pH, coloured by diagnosis
  d <- donor_p
  d$y <- factor(d$y, levels = c("Control", "Schizophrenia"))
  rho <- cor_tab$spearman_rho[cor_tab$probability == "Random forest (raw genes)" & cor_tab$covariate == "brain_pH"]
  p1 <- ggplot(d, aes(x = brain_pH, y = p_rf, colour = y)) +
    geom_point(size = 2, alpha = 0.8) +
    geom_smooth(aes(group = 1), method = "lm", se = FALSE, colour = "black", linewidth = 0.5) +
    scale_colour_manual(values = c(Control = "steelblue", Schizophrenia = "firebrick")) +
    labs(x = "Brain pH", y = "Random forest P(schizophrenia)\n(mean over test splits)", colour = NULL,
         caption = sprintf("Spearman rho = %.2f, n = %d donors", rho, nrow(d)))
  save_plot(p1, "taskB_SZ_vs_Control_AnCg", "fig9_ph_check_rf_vs_ph", width = 6, height = 4.5)

  long <- reshape(ph_auc[, c("seed", "RF_raw", "RF_covariate_adjusted", "Covariates_only")],
                  direction = "long", varying = c("RF_raw", "RF_covariate_adjusted", "Covariates_only"),
                  v.names = "auc", timevar = "model",
                  times = c("RF_raw", "RF_covariate_adjusted", "Covariates_only"), idvar = "seed")
  long$model <- factor(long$model, levels = c("RF_raw", "RF_covariate_adjusted", "Covariates_only"),
                       labels = c("RF, raw genes", "RF, covariate-adjusted genes", "Covariates only"))
  p2 <- ggplot(long, aes(x = auc, y = model)) +
    geom_vline(xintercept = 0.5, linetype = "dashed", colour = "grey50") +
    geom_boxplot(outlier.shape = NA, width = 0.5) +
    geom_jitter(height = 0.12, alpha = 0.5, size = 1.2) +
    labs(x = paste0("Test AUC (", n_ph_splits, " random donor splits)"), y = NULL)
  save_plot(p2, "taskB_SZ_vs_Control_AnCg", "fig10_ph_check_auc", width = 6.5, height = 3.5)

  ph_check <- list(per_split = ph_auc, per_donor = donor_p, correlations = cor_tab,
                   pooled_auc = pooled, lrt = lrt_tab)
}


# ---- 5. Reproducibility ----------------------------------------------------------------

print(sessionInfo())
message("\nDone. Results are in the objects out_A, out_B and ph_check (nothing was saved to disk).")
