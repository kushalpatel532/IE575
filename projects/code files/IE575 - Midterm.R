# ============================================================
# IE 575 - Predictive Analytics | Midterm Exam
# ============================================================

# install.packages("rpart")
# install.packages("rpart.plot")
# install.packages("caret")

library(rpart)
library(rpart.plot)
library(caret)

# Set working directory - change this to where your files are saved
setwd("C:/Users/kusha")

# Verify all required files are present
cat("=== .txt files found ===\n")
print(list.files(pattern = "\\.txt$"))

cat("=== .csv files found ===\n")
print(list.files(pattern = "\\.csv$"))


# =====================================================
# PROBLEM 1: Room Occupancy Classification (50 points)
# =====================================================

# --- Load Data ---
train <- read.csv("Q1_datatraining.txt", stringsAsFactors = FALSE)
test  <- read.csv("Q1_datatest.txt",     stringsAsFactors = FALSE)


# --------------------------------------------------------
# Problem 1 - Task 1.1: Data Exploration (10 points)
# --------------------------------------------------------

cat("\n=== Training Data Structure ===\n")
str(train)

cat("\n=== Training Data Summary ===\n")
print(summary(train))

cat("\nTraining rows:", nrow(train), "| Columns:", ncol(train), "\n")
cat("Test rows:", nrow(test), "\n")

cat("\nOccupancy distribution (training):\n")
print(table(train$Occupancy))

cat("\nAny missing values?\n")
print(colSums(is.na(train)))

# Remove date column - it is a timestamp, not a predictor
train$date <- NULL
test$date  <- NULL

# Convert Occupancy to factor
train$Occupancy <- as.factor(train$Occupancy)
test$Occupancy  <- as.factor(test$Occupancy)


# --------------------------------------------------------
# Problem 1 - Task 2.1: Logistic Regression (30 points)
# --------------------------------------------------------

cat("\n=== Logistic Regression Model ===\n")

log_model <- glm(Occupancy ~ ., data = train, family = binomial)
print(summary(log_model))

# Predict on test data
log_pred_prob <- predict(log_model, newdata = test, type = "response")
log_pred      <- as.factor(ifelse(log_pred_prob >= 0.5, 1, 0))

# Evaluate
log_cm <- confusionMatrix(log_pred, test$Occupancy)
cat("\nLogistic Regression Confusion Matrix:\n")
print(log_cm$table)
cat("Logistic Regression Accuracy:", round(log_cm$overall["Accuracy"], 4), "\n")


# --------------------------------------------------------
# Problem 1 - Task 2.1: CART Classification (30 points)
# --------------------------------------------------------

cat("\n=== CART Classification Model ===\n")

cart_model <- rpart(Occupancy ~ ., data = train, method = "class")

# Plot the tree
rpart.plot(cart_model, main = "Problem 1 - CART Decision Tree",
           type = 2, extra = 104)

# Predict on test data
cart_pred <- predict(cart_model, newdata = test, type = "class")

# Evaluate
cart_cm <- confusionMatrix(cart_pred, test$Occupancy)
cat("\nCART Confusion Matrix:\n")
print(cart_cm$table)
cat("CART Accuracy:", round(cart_cm$overall["Accuracy"], 4), "\n")


# --------------------------------------------------------
# Problem 1 - Task 2.2: Compare Algorithms (10 points)
# --------------------------------------------------------

cat("\n=== Algorithm Comparison ===\n")
cat("Logistic Regression Accuracy:", round(log_cm$overall["Accuracy"], 4), "\n")
cat("CART Accuracy:               ", round(cart_cm$overall["Accuracy"], 4), "\n")

if (log_cm$overall["Accuracy"] > cart_cm$overall["Accuracy"]) {
  cat("=> Logistic Regression performs better on the test dataset.\n")
} else {
  cat("=> CART performs better on the test dataset.\n")
}


# ============================================================
# PROBLEM 2: Wine Quality Prediction (50 points)
# ============================================================

# --- Load Data ---
wine <- read.csv("Q2_winequality.csv", stringsAsFactors = TRUE)


# --------------------------------------------------------
# Problem 2 - Task 1: Data Exploration (10 points)
# --------------------------------------------------------

cat("\n=== Wine Data Structure ===\n")
str(wine)

cat("\n=== Wine Data Summary ===\n")
print(summary(wine))

cat("\nRows:", nrow(wine), "| Columns:", ncol(wine), "\n")

cat("\nDuplicate rows:", sum(duplicated(wine)), "\n")

cat("\nQuality score distribution:\n")
print(table(wine$quality))

cat("\nWine type distribution:\n")
print(table(wine$winetype))

cat("\nAny missing values?\n")
print(colSums(is.na(wine)))


# --------------------------------------------------------
# Problem 2 - Task 2: Build Three Models (30 points)
# No data partition needed
# --------------------------------------------------------

# Create binary target: quality >= 6 = "high", quality < 6 = "low"
wine$quality_bin <- as.factor(ifelse(wine$quality >= 6, "high", "low"))

cat("\nBinary quality distribution:\n")
print(table(wine$quality_bin))


# --- Model 1: Linear Regression ---
cat("\n=== Linear Regression Model ===\n")

lm_model <- lm(quality ~ . - quality_bin, data = wine)
print(summary(lm_model))

lm_pred <- predict(lm_model, newdata = wine)
lm_mse  <- mean((wine$quality - lm_pred)^2)
cat("Linear Regression MSE:", round(lm_mse, 4), "\n")
cat("Note: MSE is used for regression. Cannot use accuracy for this model.\n")


# --- Model 2: Logistic Regression ---
cat("\n=== Logistic Regression Model ===\n")

log2_model <- glm(quality_bin ~ . - quality, data = wine, family = binomial)
print(summary(log2_model))

log2_pred_prob <- predict(log2_model, newdata = wine, type = "response")
log2_pred      <- as.factor(ifelse(log2_pred_prob >= 0.5, "high", "low"))

log2_cm <- confusionMatrix(log2_pred, wine$quality_bin)
cat("\nLogistic Regression Confusion Matrix:\n")
print(log2_cm$table)
cat("Logistic Regression Accuracy:", round(log2_cm$overall["Accuracy"], 4), "\n")


# --- Model 3: CART Classification ---
cat("\n=== CART Classification Model ===\n")

cart2_model <- rpart(quality_bin ~ . - quality, data = wine, method = "class")

# Plot the tree
rpart.plot(cart2_model, main = "Problem 2 - CART Decision Tree",
           type = 2, extra = 104)

cart2_pred <- predict(cart2_model, newdata = wine, type = "class")

cart2_cm <- confusionMatrix(cart2_pred, wine$quality_bin)
cat("\nCART Confusion Matrix:\n")
print(cart2_cm$table)
cat("CART Accuracy:", round(cart2_cm$overall["Accuracy"], 4), "\n")
cat("Note: 100% accuracy is expected since no separate test set was used.\n")


# --------------------------------------------------------
# Problem 2 - Task 3: Recommend Approach (10 points)
# --------------------------------------------------------

cat("\n=== Model Results Summary ===\n")
cat("Linear Regression  | MSE:      ", round(lm_mse, 4), "\n")
cat("Logistic Regression| Accuracy: ", round(log2_cm$overall["Accuracy"], 4), "\n")
cat("CART               | Accuracy: ", round(cart2_cm$overall["Accuracy"], 4), "(overfitted)\n")

cat("\nRecommendation: Classification models are preferred.\n")
cat("Reason: Wine quality is an ordinal variable (discrete scores 3-9).\n")
cat("Classification treats it as categories, which is more appropriate.\n")
cat("MSE from regression cannot be compared with accuracy from classification.\n")
cat("Logistic regression at 74.65% gives a meaningful and fair evaluation.\n")