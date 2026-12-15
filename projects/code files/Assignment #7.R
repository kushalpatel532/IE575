# ============================================================
# Exercise 7 – Neural Network Classification (Heart Attack)
# IE 575 / INFSY 565
# ============================================================

# ── Install / load packages ──────────────────────────────────
if (!require("readxl"))  install.packages("readxl")
if (!require("nnet"))    install.packages("nnet")
if (!require("caret"))   install.packages("caret")
if (!require("C50"))     install.packages("C50")

library(readxl)
library(nnet)
library(caret)
library(C50)

# ── 1. Load & Prepare Data ───────────────────────────────────
file_path <- file.choose()

cat("You selected:", file_path, "\n\n")

# Load the file
df <- read_excel(file_path, sheet = "Patient Data")

df <- as.data.frame(df)

cat("File loaded successfully!\n")
cat("Rows:", nrow(df), "| Columns:", ncol(df), "\n\n")

# Convert all categorical columns to factors
cat_cols <- c("gender", "diabetes", "smoker", "active", "obesity",
              "heartattack_s", "bp", "cholesteral")
for (col in cat_cols) df[[col]] <- as.factor(df[[col]])

##df <- read_excel("Patient_Data.xlsx", sheet = "Patient Data")
##df <- as.data.frame(df)

# Convert all categorical columns to factors
##cat_cols <- c("gender", "diabetes", "smoker", "active", "obesity",
           #   "heartattack_s", "bp", "cholesteral")
##for (col in cat_cols) df[[col]] <- as.factor(df[[col]])

# ── 2. Explore Data ──────────────────────────────────────────
cat("=== Data Exploration ===\n")
cat("Dimensions:", dim(df), "\n")
str(df)
summary(df)

cat("\nMissing values per column:\n")
print(colSums(is.na(df)))         # Should all be 0

cat("\nTarget variable distribution:\n")
print(table(df$heartattack_s))
print(round(prop.table(table(df$heartattack_s)) * 100, 1))

# ============================================================
# QUESTION 1 – Neural Network, Full Data (No Partition)
# ============================================================
cat("\n=== Question 1: Neural Network – Full Dataset ===\n")

set.seed(42)
nn_full <- nnet(heartattack_s ~ .,
                data  = df,
                size  = 5,      # 5 hidden nodes
                maxit = 200,    # max 200 iterations
                trace = FALSE)

# In-sample predictions
pred_full <- predict(nn_full, df, type = "class")
cm_full   <- confusionMatrix(as.factor(pred_full), df$heartattack_s)
print(cm_full)

cat("\nTraining Accuracy:", round(cm_full$overall["Accuracy"] * 100, 2), "%\n")
cat("Kappa:            ", round(cm_full$overall["Kappa"], 4), "\n")
cat("Sensitivity:      ", round(cm_full$byClass["Sensitivity"] * 100, 2), "%\n")
cat("Specificity:      ", round(cm_full$byClass["Specificity"] * 100, 2), "%\n")
cat("Pos Pred Value:   ", round(cm_full$byClass["Pos Pred Value"] * 100, 2), "%\n")
cat("Neg Pred Value:   ", round(cm_full$byClass["Neg Pred Value"] * 100, 2), "%\n")

# ============================================================
# QUESTION 2 – Compare with C5.0 from Exercise 6
# ============================================================
cat("\n=== Question 2: Neural Network vs C5.0 (Full Data) ===\n")

set.seed(42)
target   <- df$heartattack_s
features <- df[, setdiff(names(df), "heartattack_s")]

# Rebuild C5.0 from Exercise 6
c50_full <- C5.0(x = features, y = target, trials = 1)
pred_c50 <- predict(c50_full, features)
cm_c50   <- confusionMatrix(pred_c50, target)
print(cm_c50)

# Side-by-side comparison
cat("\n--- Accuracy Comparison (Full Data, In-Sample) ---\n")
cat(sprintf("%-25s %s\n", "Metric", "C5.0        Neural Network"))
cat(sprintf("%-25s %-12s %s\n", "Training Accuracy",
            paste0(round(cm_c50$overall["Accuracy"]  * 100, 2), "%"),
            paste0(round(cm_full$overall["Accuracy"] * 100, 2), "%")))
cat(sprintf("%-25s %-12s %s\n", "Kappa",
            round(cm_c50$overall["Kappa"],  4),
            round(cm_full$overall["Kappa"], 4)))
cat(sprintf("%-25s %-12s %s\n", "Sensitivity",
            paste0(round(cm_c50$byClass["Sensitivity"]  * 100, 2), "%"),
            paste0(round(cm_full$byClass["Sensitivity"] * 100, 2), "%")))
cat(sprintf("%-25s %-12s %s\n", "Specificity",
            paste0(round(cm_c50$byClass["Specificity"]  * 100, 2), "%"),
            paste0(round(cm_full$byClass["Specificity"] * 100, 2), "%")))

# ============================================================
# QUESTION 3 – 80:20 Partition + Model Improvement
# ============================================================
cat("\n=== Question 3: Neural Network – 80/20 Partition ===\n")

set.seed(42)
trainIndex <- createDataPartition(df$heartattack_s, p = 0.80, list = FALSE)
train_df   <- df[ trainIndex, ]
test_df    <- df[-trainIndex, ]
cat("Train records:", nrow(train_df), "| Test records:", nrow(test_df), "\n")

# ── Base model (size = 5, maxit = 200) ──────────────────────
set.seed(42)
nn_part <- nnet(heartattack_s ~ .,
                data  = train_df,
                size  = 5,
                maxit = 200,
                trace = FALSE)

pred_train <- predict(nn_part, train_df, type = "class")
pred_test  <- predict(nn_part, test_df,  type = "class")

cm_train <- confusionMatrix(as.factor(pred_train), train_df$heartattack_s)
cm_test  <- confusionMatrix(as.factor(pred_test),  test_df$heartattack_s)

cat("\n-- Base Model (size=5, maxit=200) --\n")
cat("Train Accuracy:", round(cm_train$overall["Accuracy"] * 100, 2), "%\n")
cat("Test  Accuracy:", round(cm_test$overall["Accuracy"]  * 100, 2), "%\n")
cat("Train Kappa:   ", round(cm_train$overall["Kappa"], 4), "\n")
cat("Test  Kappa:   ", round(cm_test$overall["Kappa"],  4), "\n")
print(cm_test)

# ── Improvement 1: Larger network + more iterations ─────────
cat("\n-- Improvement 1: size=10, maxit=500 --\n")
set.seed(42)
nn_large <- nnet(heartattack_s ~ .,
                 data  = train_df,
                 size  = 10,
                 maxit = 500,
                 trace = FALSE)

pred_lg <- predict(nn_large, test_df, type = "class")
cm_lg   <- confusionMatrix(as.factor(pred_lg), test_df$heartattack_s)
cat("Test Accuracy:", round(cm_lg$overall["Accuracy"] * 100, 2), "%\n")
cat("Test Kappa:   ", round(cm_lg$overall["Kappa"], 4), "\n")
print(cm_lg)

# ── Improvement 2: Caret with 5-fold CV + scaling + decay ───
cat("\n-- Improvement 2: Caret CV tuning (size + decay + scaling) --\n")

ctrl <- trainControl(
  method          = "cv",
  number          = 5,
  classProbs      = TRUE,
  savePredictions = "final"
)

set.seed(42)
nn_tuned <- train(
  heartattack_s ~ .,
  data       = train_df,
  method     = "nnet",
  trControl  = ctrl,
  preProcess = c("center", "scale"),   # StandardScaler – critical for NN
  tuneGrid   = expand.grid(
    size  = c(5, 10),
    decay = c(0, 0.01, 0.1)
  ),
  maxit  = 300,
  trace  = FALSE
)

print(nn_tuned)
cat("\nBest size :", nn_tuned$bestTune$size,  "\n")
cat("Best decay:", nn_tuned$bestTune$decay, "\n")

pred_tuned <- predict(nn_tuned, test_df)
cm_tuned   <- confusionMatrix(pred_tuned, test_df$heartattack_s)
print(cm_tuned)

# ── Final Summary ────────────────────────────────────────────
cat("\n=== Final Summary ===\n")
cat(sprintf("%-35s %s\n", "Model", "Test Accuracy  Test Kappa"))
cat(sprintf("%-35s %-14s %s\n",
            "Base NN (size=5, maxit=200)",
            paste0(round(cm_test$overall["Accuracy"]   * 100, 2), "%"),
            round(cm_test$overall["Kappa"], 4)))
cat(sprintf("%-35s %-14s %s\n",
            "Larger NN (size=10, maxit=500)",
            paste0(round(cm_lg$overall["Accuracy"]     * 100, 2), "%"),
            round(cm_lg$overall["Kappa"], 4)))
cat(sprintf("%-35s %-14s %s\n",
            "Tuned NN (CV + scaling + decay)",
            paste0(round(cm_tuned$overall["Accuracy"]  * 100, 2), "%"),
            round(cm_tuned$overall["Kappa"], 4)))
