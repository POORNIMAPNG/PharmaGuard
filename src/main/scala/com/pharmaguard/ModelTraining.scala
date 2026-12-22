package com.pharmaguard

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.classification.{
  LogisticRegression, LogisticRegressionModel,
  RandomForestClassifier, RandomForestClassificationModel,
  GBTClassifier, GBTClassificationModel
}
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import org.apache.spark.storage.StorageLevel
import java.io.File
import scala.util.control.NonFatal

/**
 * ModelTraining
 *
 * Phase 3: Machine Learning Model Training and Evaluation for PharmaGuard.
 *
 * Trains and evaluates three Spark MLlib binary classification algorithms on
 * the preprocessed pharmaceutical supply chain transactions:
 * 1. Logistic Regression (Linear baseline with L2 regularization)
 * 2. Random Forest Classifier (Bagged ensemble of decision trees)
 * 3. Gradient-Boosted Trees (GBT) Classifier (Sequential gradient boosting)
 *
 * Methodological Safeguards:
 * - Training dataset: data/processed/train (strictly isolated, group-aware chronological split)
 * - Testing dataset : data/processed/test (untouched during training/hyperparameter selection)
 * - Evaluation metrics computed via distributed Spark DataFrame operations (zero full collect)
 * - Fraud is explicitly identified as the positive class (label = 1.0)
 * - Confusion matrix (TP, TN, FP, FN) generated for each model
 * - Fixed random seeds applied where supported (seed = 42L)
 * - Models saved to separate directories under models/ without overwriting existing files
 */
object ModelTraining {

  /** Container for model evaluation metrics and timing */
  case class EvaluationMetrics(
    modelName: String,
    accuracy: Double,
    precision: Double,
    recall: Double,
    f1Score: Double,
    rocAuc: Double,
    prAuc: Double,
    tp: Long,
    tn: Long,
    fp: Long,
    fn: Long,
    trainingTimeSec: Double,
    evaluationTimeSec: Double
  )

  def main(args: Array[String]): Unit = {
    println("=================================================================================")
    println("  PharmaGuard – Phase 3: ML Model Training & Evaluation (Spark MLlib)            ")
    println("=================================================================================")

    val trainPath = "data/processed/train"
    val testPath = "data/processed/test"
    val modelsBaseDir = "models"

    // 1. Verify existence of preprocessed datasets before initializing Spark
    val trainDir = new File(trainPath)
    val testDir = new File(testPath)

    if (!trainDir.exists() || !testDir.exists()) {
      System.err.println(s"[ERROR] Processed datasets not found.")
      System.err.println(s" Train exists (${trainDir.exists()}): ${trainDir.getAbsolutePath}")
      System.err.println(s" Test exists  (${testDir.exists()}): ${testDir.getAbsolutePath}")
      System.err.println("Please run DataPreprocessing and ProcessedDataValidation first.")
      System.exit(1)
    }

    // 2. Initialize local SparkSession matching project architecture
    val spark: SparkSession = SparkSession.builder()
      .appName("PharmaGuard-ModelTraining")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    var trainDf: DataFrame = null
    var testDf: DataFrame = null
    var hasError: Boolean = false

    try {
      println(s"\n>>> Loading preprocessed datasets from Parquet...")
      println(s" - Training data: $trainPath")
      println(s" - Testing data : $testPath")

      trainDf = spark.read.parquet(trainPath)
      testDf = spark.read.parquet(testPath)

      // Persist datasets in memory/disk to accelerate multi-model training passes
      trainDf.persist(StorageLevel.MEMORY_AND_DISK)
      testDf.persist(StorageLevel.MEMORY_AND_DISK)

      val trainCount = trainDf.count()
      val testCount = testDf.count()

      println(f" - Loaded Training Records : $trainCount%,d (Features dimension: 43)")
      println(f" - Loaded Testing Records  : $testCount%,d (Untouched test partition)")

      // Binary classification evaluators for threshold-independent ranking metrics
      val rocAucEvaluator = new BinaryClassificationEvaluator()
        .setLabelCol("label")
        .setRawPredictionCol("rawPrediction")
        .setMetricName("areaUnderROC")

      val prAucEvaluator = new BinaryClassificationEvaluator()
        .setLabelCol("label")
        .setRawPredictionCol("rawPrediction")
        .setMetricName("areaUnderPR")

      val evaluationResults = collection.mutable.ArrayBuffer[EvaluationMetrics]()

      // Ensure base models directory exists
      val modelsDir = new File(modelsBaseDir)
      if (!modelsDir.exists()) {
        modelsDir.mkdirs()
      }

      // =========================================================================
      // MODEL 1: LOGISTIC REGRESSION (Linear Baseline)
      // =========================================================================
      println("\n=================================================================================")
      println("1. TRAINING: LOGISTIC REGRESSION (L2 Regularized)                                 ")
      println("=================================================================================")
      val lr = new LogisticRegression()
        .setFeaturesCol("features")
        .setLabelCol("label")
        .setPredictionCol("prediction")
        .setRawPredictionCol("rawPrediction")
        .setProbabilityCol("probability")
        .setMaxIter(100)
        .setRegParam(0.01)
        .setElasticNetParam(0.0)
        .setStandardization(false) // Features are already scaled by StandardScaler in preprocessing

      println(" - Fitting LogisticRegression on training dataset...")
      val lrTrainStart = System.nanoTime()
      val lrModel: LogisticRegressionModel = lr.fit(trainDf)
      val lrTrainDurationSec = (System.nanoTime() - lrTrainStart) / 1e9
      println(f" - Training completed in $lrTrainDurationSec%.2f seconds.")

      println(" - Evaluating on untouched test dataset...")
      val lrEvalStart = System.nanoTime()
      var lrPredictions: DataFrame = null
      val lrMetrics = try {
        lrPredictions = lrModel.transform(testDf).persist(StorageLevel.MEMORY_AND_DISK)
        val m = evaluatePredictions(
          predictionsDf = lrPredictions,
          modelName = "Logistic Regression",
          rocEvaluator = rocAucEvaluator,
          prEvaluator = prAucEvaluator,
          trainTimeSec = lrTrainDurationSec
        )
        val lrEvalDurationSec = (System.nanoTime() - lrEvalStart) / 1e9
        m.copy(evaluationTimeSec = lrEvalDurationSec)
      } finally {
        if (lrPredictions != null) {
          try { lrPredictions.unpersist() } catch { case NonFatal(_) => () }
        }
      }

      printModelReport(lrMetrics)
      evaluationResults += lrMetrics

      // Save Logistic Regression Model safely without overwriting
      val lrSavePath = s"$modelsBaseDir/logistic_regression"
      saveModelSafely(p => lrModel.save(p), lrSavePath, "Logistic Regression Model")

      // =========================================================================
      // MODEL 2: RANDOM FOREST CLASSIFIER (Ensemble of Decision Trees)
      // =========================================================================
      println("\n=================================================================================")
      println("2. TRAINING: RANDOM FOREST CLASSIFIER (Bagged Ensemble)                         ")
      println("=================================================================================")
      val rf = new RandomForestClassifier()
        .setFeaturesCol("features")
        .setLabelCol("label")
        .setPredictionCol("prediction")
        .setRawPredictionCol("rawPrediction")
        .setProbabilityCol("probability")
        .setNumTrees(50)
        .setMaxDepth(10)
        .setSeed(42L) // Fixed random seed for deterministic tree construction

      println(" - Fitting RandomForestClassifier (50 trees, maxDepth=10, seed=42) on training set...")
      val rfTrainStart = System.nanoTime()
      val rfModel: RandomForestClassificationModel = rf.fit(trainDf)
      val rfTrainDurationSec = (System.nanoTime() - rfTrainStart) / 1e9
      println(f" - Training completed in $rfTrainDurationSec%.2f seconds.")

      println(" - Evaluating on untouched test dataset...")
      val rfEvalStart = System.nanoTime()
      var rfPredictions: DataFrame = null
      val rfMetrics = try {
        rfPredictions = rfModel.transform(testDf).persist(StorageLevel.MEMORY_AND_DISK)
        val m = evaluatePredictions(
          predictionsDf = rfPredictions,
          modelName = "Random Forest",
          rocEvaluator = rocAucEvaluator,
          prEvaluator = prAucEvaluator,
          trainTimeSec = rfTrainDurationSec
        )
        val rfEvalDurationSec = (System.nanoTime() - rfEvalStart) / 1e9
        m.copy(evaluationTimeSec = rfEvalDurationSec)
      } finally {
        if (rfPredictions != null) {
          try { rfPredictions.unpersist() } catch { case NonFatal(_) => () }
        }
      }

      printModelReport(rfMetrics)
      evaluationResults += rfMetrics

      // Save Random Forest Model safely without overwriting
      val rfSavePath = s"$modelsBaseDir/random_forest"
      saveModelSafely(p => rfModel.save(p), rfSavePath, "Random Forest Model")

      // =========================================================================
      // MODEL 3: GRADIENT-BOOSTED TREES (GBT) CLASSIFIER
      // =========================================================================
      println("\n=================================================================================")
      println("3. TRAINING: GRADIENT-BOOSTED TREES (GBT) CLASSIFIER                            ")
      println("=================================================================================")
      val gbt = new GBTClassifier()
        .setFeaturesCol("features")
        .setLabelCol("label")
        .setPredictionCol("prediction")
        .setRawPredictionCol("rawPrediction")
        .setMaxIter(30)
        .setMaxDepth(5)
        .setStepSize(0.1)
        .setSeed(42L) // Fixed random seed for reproducible boosting iterations

      println(" - Fitting GBTClassifier (30 iterations, maxDepth=5, stepSize=0.1, seed=42) on training set...")
      val gbtTrainStart = System.nanoTime()
      val gbtModel: GBTClassificationModel = gbt.fit(trainDf)
      val gbtTrainDurationSec = (System.nanoTime() - gbtTrainStart) / 1e9
      println(f" - Training completed in $gbtTrainDurationSec%.2f seconds.")

      println(" - Evaluating on untouched test dataset...")
      val gbtEvalStart = System.nanoTime()
      var gbtPredictions: DataFrame = null
      val gbtMetrics = try {
        gbtPredictions = gbtModel.transform(testDf).persist(StorageLevel.MEMORY_AND_DISK)
        val m = evaluatePredictions(
          predictionsDf = gbtPredictions,
          modelName = "GBT Classifier",
          rocEvaluator = rocAucEvaluator,
          prEvaluator = prAucEvaluator,
          trainTimeSec = gbtTrainDurationSec
        )
        val gbtEvalDurationSec = (System.nanoTime() - gbtEvalStart) / 1e9
        m.copy(evaluationTimeSec = gbtEvalDurationSec)
      } finally {
        if (gbtPredictions != null) {
          try { gbtPredictions.unpersist() } catch { case NonFatal(_) => () }
        }
      }

      printModelReport(gbtMetrics)
      evaluationResults += gbtMetrics

      // Save GBT Model safely without overwriting
      val gbtSavePath = s"$modelsBaseDir/gbt"
      saveModelSafely(p => gbtModel.save(p), gbtSavePath, "GBT Model")

      // =========================================================================
      // FINAL MODEL COMPARISON & REPORT
      // =========================================================================
      printComparisonTable(evaluationResults.toSeq, testCount)

    } catch {
      case NonFatal(ex) =>
        System.err.println(s"\n[ERROR] Exception encountered during model training: ${ex.getMessage}")
        ex.printStackTrace()
        hasError = true
    } finally {
      // Cleanly unpersist DataFrames and terminate SparkSession
      if (trainDf != null) {
        try { trainDf.unpersist() } catch { case NonFatal(_) => () }
      }
      if (testDf != null) {
        try { testDf.unpersist() } catch { case NonFatal(_) => () }
      }
      spark.stop()
      println("\nSparkSession stopped cleanly.")
    }

    if (hasError) {
      System.exit(1)
    }
  }

  /**
   * Evaluates model predictions using distributed Spark aggregations.
   * Derives Accuracy, Precision, Recall, and F1-score for the positive class (Fraud = 1.0)
   * directly from a single-pass confusion matrix, completely avoiding full dataset collect().
   */
  private def evaluatePredictions(
    predictionsDf: DataFrame,
    modelName: String,
    rocEvaluator: BinaryClassificationEvaluator,
    prEvaluator: BinaryClassificationEvaluator,
    trainTimeSec: Double
  ): EvaluationMetrics = {
    // Distributed single-pass confusion matrix calculation
    val cmRow = predictionsDf.select(
      count(when(col("label") === 1.0 && col("prediction") === 1.0, 1)).alias("tp"),
      count(when(col("label") === 0.0 && col("prediction") === 0.0, 1)).alias("tn"),
      count(when(col("label") === 0.0 && col("prediction") === 1.0, 1)).alias("fp"),
      count(when(col("label") === 1.0 && col("prediction") === 0.0, 1)).alias("fn")
    ).head()

    val tp = cmRow.getAs[Long]("tp")
    val tn = cmRow.getAs[Long]("tn")
    val fp = cmRow.getAs[Long]("fp")
    val fn = cmRow.getAs[Long]("fn")
    val total = tp + tn + fp + fn

    // Standard binary classification metrics (positive class = Fraud / label 1.0)
    val accuracy = if (total > 0) (tp + tn).toDouble / total.toDouble else 0.0
    val precision = if (tp + fp > 0) tp.toDouble / (tp + fp).toDouble else 0.0
    val recall = if (tp + fn > 0) tp.toDouble / (tp + fn).toDouble else 0.0
    val f1Score = if (precision + recall > 0.0) 2.0 * (precision * recall) / (precision + recall) else 0.0

    // Distributed ranking metrics
    val rocAuc = rocEvaluator.evaluate(predictionsDf)
    val prAuc = prEvaluator.evaluate(predictionsDf)

    EvaluationMetrics(
      modelName = modelName,
      accuracy = accuracy,
      precision = precision,
      recall = recall,
      f1Score = f1Score,
      rocAuc = rocAuc,
      prAuc = prAuc,
      tp = tp,
      tn = tn,
      fp = fp,
      fn = fn,
      trainingTimeSec = trainTimeSec,
      evaluationTimeSec = 0.0 // Measured around transform, caching, and evaluation actions
    )
  }

  /** Prints an individual model's confusion matrix and metrics report */
  private def printModelReport(m: EvaluationMetrics): Unit = {
    val actualLegit = m.tn + m.fp
    val actualFraud = m.fn + m.tp
    val total = actualLegit + actualFraud

    println("\n  --- Confusion Matrix ---")
    println(f"  ${""}%-30s | ${"Predicted Legit (0.0)"}%-24s | ${"Predicted Fraud (1.0)"}%-24s | ${"Total Actual"}%-14s")
    println("  " + "-" * 98)
    println(f"  ${"Actual Legit (0.0)"}%-30s | TN = ${m.tn}%,10d (${(m.tn.toDouble / actualLegit) * 100.0}%5.2f%%) | FP = ${m.fp}%,10d (${(m.fp.toDouble / actualLegit) * 100.0}%5.2f%%) | $actualLegit%,12d")
    println(f"  ${"Actual Fraud (1.0) [POSITIVE]"}%-30s | FN = ${m.fn}%,10d (${(m.fn.toDouble / actualFraud) * 100.0}%5.2f%%) | TP = ${m.tp}%,10d (${(m.tp.toDouble / actualFraud) * 100.0}%5.2f%%) | $actualFraud%,12d")
    println("  " + "-" * 98)
    println(f"  ${"Total Predicted"}%-30s | ${(m.tn + m.fn)}%,24d | ${(m.fp + m.tp)}%,24d | $total%,12d")

    println("\n  --- Classification Performance (Positive Class: Fraud = 1.0) ---")
    println(f"   * Accuracy        : ${m.accuracy * 100.0}%6.2f%%   (Overall classification accuracy)")
    println(f"   * Precision       : ${m.precision * 100.0}%6.2f%%   (TP / [TP + FP] - Precision when predicting fraud)")
    println(f"   * Recall          : ${m.recall * 100.0}%6.2f%%   (TP / [TP + FN] - True Positive Rate / fraud interception rate)")
    println(f"   * F1-Score        : ${m.f1Score}%6.4f    (Harmonic mean of precision and recall)")
    println(f"   * ROC-AUC         : ${m.rocAuc}%6.4f    (Area under ROC curve)")
    println(f"   * PR-AUC          : ${m.prAuc}%6.4f    (Area under Precision-Recall curve)")
    println(f"   * Training Time   : ${m.trainingTimeSec}%6.2f s")
    println(f"   * Evaluation Time : ${m.evaluationTimeSec}%6.2f s")
  }

  /** Prints a comprehensive side-by-side comparison table of all evaluated models */
  private def printComparisonTable(metricsList: Seq[EvaluationMetrics], testCount: Long): Unit = {
    println("\n" + "=" * 132)
    println(f"  PHARMAGUARD – MODEL PERFORMANCE COMPARISON (TEST DATASET: $testCount%,d RECORDS)")
    println("=" * 132)
    println(f" ${"Model Name"}%-22s | ${"Accuracy"}%-9s | ${"Precision"}%-10s | ${"Recall"}%-9s | ${"F1-Score"}%-9s | ${"ROC-AUC"}%-9s | ${"PR-AUC"}%-9s | ${"Train (s)"}%-9s")
    println("-" * 132)
    for (m <- metricsList) {
      println(f" ${m.modelName}%-22s | ${m.accuracy * 100.0}%7.2f%% | ${m.precision * 100.0}%8.2f%% | ${m.recall * 100.0}%7.2f%% | ${m.f1Score}%9.4f | ${m.rocAuc}%9.4f | ${m.prAuc}%9.4f | ${m.trainingTimeSec}%7.1fs")
    }
    println("=" * 132)

    println(" NOTE: These test-set metrics represent final, unbiased model evaluation on the held-out partition.")
    println(" In accordance with ML methodology, test results must NOT be used for hyperparameter tuning or model selection.")
    println("=" * 132)
  }

  /** Saves a Spark ML model only if target directory does not already exist */
  private def saveModelSafely(saveFn: String => Unit, path: String, modelName: String): Unit = {
    val targetDir = new File(path)
    if (targetDir.exists()) {
      println(s" [WARN] Directory '$path' already exists. Preserving existing model and skipping save to prevent overwrite.")
    } else {
      saveFn(path)
      println(s" [INFO] $modelName successfully saved to: $path")
    }
  }
}
