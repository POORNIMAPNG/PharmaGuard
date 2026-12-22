package com.pharmaguard

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.ml.classification.{
  LogisticRegression, LogisticRegressionModel,
  RandomForestClassifier, RandomForestClassificationModel,
  GBTClassifier, GBTClassificationModel
}
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.storage.StorageLevel
import java.io.{File, PrintWriter}
import java.time.Instant
import scala.collection.mutable.ListBuffer
import scala.util.control.NonFatal

/**
 * ModelTuning
 *
 * Phase 4: Systematic Validation-Based Hyperparameter Tuning & Threshold Optimization for PharmaGuard.
 *
 * Requirements & Methodological Safeguards:
 * 1. Training dataset: `data/processed/train_tuning` (strictly isolated for tuning)
 * 2. Validation dataset: `data/processed/val` (untouched tuning-evaluation partition)
 * 3. Zero Test Leakage: Held-out test partition is strictly isolated and NEVER accessed or referenced.
 * 4. Models Tuned via Grid Experiments:
 *    - Logistic Regression: regParam in {0.01, 0.1}, elasticNetParam in {0.0, 0.5}
 *    - Random Forest: numTrees in {50, 100}, maxDepth in {5, 8}, seed = 42L
 *    - Gradient-Boosted Trees: maxIter in {30, 50}, maxDepth in {3, 5}, stepSize = 0.1, seed = 42L
 * 5. Primary Metric: PR-AUC (Precision-Recall Area Under Curve), essential for imbalanced fraud data.
 *    Secondary Metrics: ROC-AUC, F1-Score, Recall, Precision, Accuracy, Confusion Matrix.
 * 6. Fraud Threshold Analysis:
 *    - Evaluates thresholds from 0.10 to 0.90 in increments of 0.05 for each algorithm's best candidate.
 *    - Distributed single-pass evaluation across all 17 thresholds (zero full collect).
 *    - Explicitly checks agreement between default model prediction (argmax) and manual threshold 0.50 rule.
 *    - Identifies threshold maximizing validation F1-score (never assuming 0.5 default).
 * 7. Model Selection & Export:
 *    - Best candidate per algorithm selected by validation PR-AUC.
 *    - Overall champion selected by validation PR-AUC.
 *    - Saved to `models/tuned/` without overwriting existing files.
 *    - Comprehensive tuning reports saved to `reports/model_tuning/` with strict overwrite guards.
 */
object ModelTuning {

  /** Container for each hyperparameter configuration and its evaluation result */
  case class HyperparameterExperiment(
    experimentId: String,
    algorithm: String,
    hyperparameters: Map[String, Any],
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
    evaluationTimeSec: Double,
    model: org.apache.spark.ml.Model[_]
  )

  /** Container for decision threshold sweep metrics */
  case class ThresholdMetric(
    threshold: Double,
    precision: Double,
    recall: Double,
    f1Score: Double,
    accuracy: Double,
    tp: Long,
    tn: Long,
    fp: Long,
    fn: Long
  )

  /** Container for boundary and agreement analysis between default model prediction and manual fraud_prob >= 0.50 rule */
  case class BoundaryAgreementReport(
    exactBoundaryCount: Long,             // Count of records where fraud_prob == 0.50 exactly
    totalDisagreements: Long,             // Count of records where default prediction != (fraud_prob >= 0.50)
    boundaryDisagreements: Long,          // Disagreements caused specifically by equality boundary (fraud_prob == 0.50 && prediction == 0.0)
    strictDisagreements: Long,            // Disagreements outside the exact 0.50 boundary (due to float precision or margin sign)
    defaultMetrics: ThresholdMetric,      // Metrics from model's built-in prediction column (argmax)
    threshold050Metrics: ThresholdMetric, // Metrics from manual threshold rule: fraud_prob >= 0.50
    agrees: Boolean                       // True if totalDisagreements == 0
  )

  def main(args: Array[String]): Unit = {
    println("=================================================================================")
    println("  PharmaGuard – Phase 4: Model Tuning & Threshold Optimization (Spark MLlib)     ")
    println("=================================================================================")

    val trainPath = "data/processed/train_tuning"
    val valPath = "data/processed/val"
    val modelsTunedBaseDir = "models/tuned"
    val reportsBaseDir = "reports/model_tuning"

    val preflightHyperparamReport = new File(s"$reportsBaseDir/hyperparameter_tuning_report.txt")
    val preflightThresholdReport = new File(s"$reportsBaseDir/threshold_tuning_report.txt")

    // 1. Preflight Report Guard: Refuse to start if target reports already exist
    val existingReports = List(preflightHyperparamReport, preflightThresholdReport).filter(_.exists())
    if (existingReports.nonEmpty) {
      System.err.println("[FATAL] Preflight safety check failed: One or more target report files already exist:")
      existingReports.foreach(f => System.err.println(s"  - ${f.getAbsolutePath}"))
      System.err.println("Aborting execution immediately before initializing Spark, loading datasets, or training models to prevent report overwrite.")
      System.exit(1)
    }

    // 2. Verify existence of training and validation datasets before starting
    val trainFile = new File(trainPath)
    val valFile = new File(valPath)

    if (!trainFile.exists()) {
      System.err.println(s"[ERROR] Tuning training dataset not found at: ${trainFile.getAbsolutePath}")
      System.err.println("Please run ValidationDataPreparation first to generate train_tuning.")
      System.exit(1)
    }
    if (!valFile.exists()) {
      System.err.println(s"[ERROR] Validation dataset not found at: ${valFile.getAbsolutePath}")
      System.err.println("Please run ValidationDataPreparation first to generate val.")
      System.exit(1)
    }

    // 3. Initialize local SparkSession matching project architecture
    val spark: SparkSession = SparkSession.builder()
      .appName("PharmaGuard-ModelTuning")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    var trainDf: DataFrame = null
    var valDf: DataFrame = null
    var hasError: Boolean = false

    try {
      println(s"\n>>> Loading tuning datasets from Parquet...")
      println(s" - Training dataset  : $trainPath")
      println(s" - Validation dataset: $valPath")

      trainDf = spark.read.parquet(trainPath)
      valDf = spark.read.parquet(valPath)

      // Persist datasets in memory/disk to accelerate multi-candidate training and evaluation
      trainDf.persist(StorageLevel.MEMORY_AND_DISK)
      valDf.persist(StorageLevel.MEMORY_AND_DISK)

      val trainCount = trainDf.count()
      val valCount = valDf.count()

      println(f" - Loaded Training Records   : $trainCount%,d records")
      println(f" - Loaded Validation Records : $valCount%,d records")

      // -----------------------------------------------------------------
      // Step 1: Input Data Quality & Label Validation Audits
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("1. INPUT DATA QUALITY & LABEL VALIDATION AUDIT                   ")
      println("-----------------------------------------------------------------")
      val trainNullLabels = trainDf.filter(col("label").isNull).count()
      val trainNullFeatures = trainDf.filter(col("features").isNull).count()
      val valNullLabels = valDf.filter(col("label").isNull).count()
      val valNullFeatures = valDf.filter(col("features").isNull).count()

      if (trainNullLabels > 0L || trainNullFeatures > 0L || valNullLabels > 0L || valNullFeatures > 0L) {
        throw new IllegalStateException(
          s"[FATAL] Null values detected in input datasets: " +
          s"train(null_labels=$trainNullLabels, null_features=$trainNullFeatures), " +
          s"val(null_labels=$valNullLabels, null_features=$valNullFeatures)"
        )
      }
      println(" [PASS] Zero null labels and zero null feature vectors in training and validation datasets.")

      // Count labels outside {0.0, 1.0}
      val trainInvalidLabels = trainDf.filter(col("label").isNull || (col("label") =!= 0.0 && col("label") =!= 1.0)).count()
      val valInvalidLabels = valDf.filter(col("label").isNull || (col("label") =!= 0.0 && col("label") =!= 1.0)).count()

      if (trainInvalidLabels > 0L) {
        throw new IllegalStateException(s"[FATAL] Training dataset contains $trainInvalidLabels invalid label(s) outside {0.0, 1.0}!")
      }
      if (valInvalidLabels > 0L) {
        throw new IllegalStateException(s"[FATAL] Validation dataset contains $valInvalidLabels invalid label(s) outside {0.0, 1.0}!")
      }
      println(" [PASS] Zero invalid labels outside {0.0, 1.0} in training and validation datasets.")

      // Count valid binary classes
      val trainLegitCount = trainDf.filter(col("label") === 0.0).count()
      val trainFraudCount = trainDf.filter(col("label") === 1.0).count()
      val valLegitCount = valDf.filter(col("label") === 0.0).count()
      val valFraudCount = valDf.filter(col("label") === 1.0).count()

      val trainValidTotal = trainLegitCount + trainFraudCount
      val valValidTotal = valLegitCount + valFraudCount

      if (trainValidTotal != trainCount) {
        throw new IllegalStateException(
          s"[FATAL] Training valid label count ($trainValidTotal: Legit=$trainLegitCount, Fraud=$trainFraudCount) " +
          s"does not equal total training row count ($trainCount)!"
        )
      }
      if (valValidTotal != valCount) {
        throw new IllegalStateException(
          s"[FATAL] Validation valid label count ($valValidTotal: Legit=$valLegitCount, Fraud=$valFraudCount) " +
          s"does not equal total validation row count ($valCount)!"
        )
      }
      println(f" [PASS] Total valid labels equal dataset count: Train ($trainValidTotal%,d == $trainCount%,d), Val ($valValidTotal%,d == $valCount%,d).")

      println(f" - Training Class Distribution   : Legit = $trainLegitCount%,10d (${trainLegitCount.toDouble / trainCount * 100.0}%5.2f%%) | Fraud = $trainFraudCount%,10d (${trainFraudCount.toDouble / trainCount * 100.0}%5.2f%%)")
      println(f" - Validation Class Distribution : Legit = $valLegitCount%,10d (${valLegitCount.toDouble / valCount * 100.0}%5.2f%%) | Fraud = $valFraudCount%,10d (${valFraudCount.toDouble / valCount * 100.0}%5.2f%%)")

      if (trainLegitCount == 0L || trainFraudCount == 0L) {
        throw new IllegalStateException(s"[FATAL] Training dataset missing a class: Legit=$trainLegitCount, Fraud=$trainFraudCount")
      }
      if (valLegitCount == 0L || valFraudCount == 0L) {
        throw new IllegalStateException(s"[FATAL] Validation dataset missing a class: Legit=$valLegitCount, Fraud=$valFraudCount")
      }
      println(" [PASS] Both classes (0.0 = Legit, 1.0 = Fraud) verified in training and validation datasets.")

      // Verify feature vector dimensionality
      val sampleVector = trainDf.select("features").head().getAs[Vector]("features")
      val actualDim = sampleVector.size
      println(s" - Detected Feature Dimension     : $actualDim dimensions")

      val vectorSizeUdf = udf((v: Vector) => if (v != null) v.size else -1)
      val nonConformingTrain = trainDf.filter(vectorSizeUdf(col("features")) =!= actualDim).count()
      val nonConformingVal = valDf.filter(vectorSizeUdf(col("features")) =!= actualDim).count()

      if (nonConformingTrain > 0L || nonConformingVal > 0L) {
        throw new IllegalStateException(s"[FATAL] Non-conforming feature vector dimensions detected!")
      }
      println(f" [PASS] All $trainCount%,d train and $valCount%,d validation rows have consistent $actualDim-dimensional features.")

      // -----------------------------------------------------------------
      // Step 2: Binary Classification Evaluators Setup
      // -----------------------------------------------------------------
      val rocAucEvaluator = new BinaryClassificationEvaluator()
        .setLabelCol("label")
        .setRawPredictionCol("rawPrediction")
        .setMetricName("areaUnderROC")

      val prAucEvaluator = new BinaryClassificationEvaluator()
        .setLabelCol("label")
        .setRawPredictionCol("rawPrediction")
        .setMetricName("areaUnderPR")

      val allExperiments = ListBuffer[HyperparameterExperiment]()

      // -----------------------------------------------------------------
      // Step 3: Logistic Regression Hyperparameter Experiments
      // Grid: regParam in {0.01, 0.1}, elasticNetParam in {0.0, 0.5}
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("2. HYPERPARAMETER EXPERIMENTS: LOGISTIC REGRESSION                               ")
      println("=================================================================================")
      val lrGrid = Seq(
        ("LR-1", 0.01, 0.0, "L2 Ridge (reg=0.01, elasticNet=0.0)"),
        ("LR-2", 0.01, 0.5, "ElasticNet (reg=0.01, elasticNet=0.5)"),
        ("LR-3", 0.10, 0.0, "L2 Ridge (reg=0.10, elasticNet=0.0)"),
        ("LR-4", 0.10, 0.5, "ElasticNet (reg=0.10, elasticNet=0.5)")
      )

      for ((expId, regParam, elasticNetParam, desc) <- lrGrid) {
        println(f"\n>>> Running Experiment [$expId]: $desc ...")
        val lr = new LogisticRegression()
          .setFeaturesCol("features")
          .setLabelCol("label")
          .setPredictionCol("prediction")
          .setRawPredictionCol("rawPrediction")
          .setProbabilityCol("probability")
          .setMaxIter(100)
          .setRegParam(regParam)
          .setElasticNetParam(elasticNetParam)
          .setStandardization(false) // Features already standardized in preprocessing

        val t0 = System.nanoTime()
        val lrModel = lr.fit(trainDf)
        val trainDuration = (System.nanoTime() - t0) / 1e9

        val evalT0 = System.nanoTime()
        var predDf: DataFrame = null
        val experiment = try {
          predDf = lrModel.transform(valDf).persist(StorageLevel.MEMORY_AND_DISK)
          val metrics = evaluateCandidate(
            predictionsDf = predDf,
            experimentId = expId,
            algorithm = "Logistic Regression",
            hyperparams = Map("regParam" -> regParam, "elasticNetParam" -> elasticNetParam, "maxIter" -> 100),
            rocEvaluator = rocAucEvaluator,
            prEvaluator = prAucEvaluator,
            trainTimeSec = trainDuration,
            model = lrModel
          )
          val evalDuration = (System.nanoTime() - evalT0) / 1e9
          metrics.copy(evaluationTimeSec = evalDuration)
        } finally {
          if (predDf != null) {
            try { predDf.unpersist() } catch { case NonFatal(_) => () }
          }
        }

        printExperimentSummary(experiment)
        allExperiments += experiment
      }

      // -----------------------------------------------------------------
      // Step 4: Random Forest Hyperparameter Experiments
      // Grid: numTrees in {50, 100}, maxDepth in {5, 8}, seed = 42L
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("3. HYPERPARAMETER EXPERIMENTS: RANDOM FOREST CLASSIFIER                          ")
      println("=================================================================================")
      val rfGrid = Seq(
        ("RF-1", 50,  5, "Random Forest (trees=50, maxDepth=5, seed=42)"),
        ("RF-2", 50,  8, "Random Forest (trees=50, maxDepth=8, seed=42)"),
        ("RF-3", 100, 5, "Random Forest (trees=100, maxDepth=5, seed=42)"),
        ("RF-4", 100, 8, "Random Forest (trees=100, maxDepth=8, seed=42)")
      )

      for ((expId, numTrees, maxDepth, desc) <- rfGrid) {
        println(f"\n>>> Running Experiment [$expId]: $desc ...")
        val rf = new RandomForestClassifier()
          .setFeaturesCol("features")
          .setLabelCol("label")
          .setPredictionCol("prediction")
          .setRawPredictionCol("rawPrediction")
          .setProbabilityCol("probability")
          .setNumTrees(numTrees)
          .setMaxDepth(maxDepth)
          .setSeed(42L)

        val t0 = System.nanoTime()
        val rfModel = rf.fit(trainDf)
        val trainDuration = (System.nanoTime() - t0) / 1e9

        val evalT0 = System.nanoTime()
        var predDf: DataFrame = null
        val experiment = try {
          predDf = rfModel.transform(valDf).persist(StorageLevel.MEMORY_AND_DISK)
          val metrics = evaluateCandidate(
            predictionsDf = predDf,
            experimentId = expId,
            algorithm = "Random Forest",
            hyperparams = Map("numTrees" -> numTrees, "maxDepth" -> maxDepth, "seed" -> 42L),
            rocEvaluator = rocAucEvaluator,
            prEvaluator = prAucEvaluator,
            trainTimeSec = trainDuration,
            model = rfModel
          )
          val evalDuration = (System.nanoTime() - evalT0) / 1e9
          metrics.copy(evaluationTimeSec = evalDuration)
        } finally {
          if (predDf != null) {
            try { predDf.unpersist() } catch { case NonFatal(_) => () }
          }
        }

        printExperimentSummary(experiment)
        allExperiments += experiment
      }

      // -----------------------------------------------------------------
      // Step 5: Gradient-Boosted Trees (GBT) Hyperparameter Experiments
      // Grid: maxIter in {30, 50}, maxDepth in {3, 5}, stepSize = 0.1, seed = 42L
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("4. HYPERPARAMETER EXPERIMENTS: GRADIENT-BOOSTED TREES (GBT)                      ")
      println("=================================================================================")
      val gbtGrid = Seq(
        ("GBT-1", 30, 3, "GBT Classifier (maxIter=30, maxDepth=3, stepSize=0.1, seed=42)"),
        ("GBT-2", 30, 5, "GBT Classifier (maxIter=30, maxDepth=5, stepSize=0.1, seed=42)"),
        ("GBT-3", 50, 3, "GBT Classifier (maxIter=50, maxDepth=3, stepSize=0.1, seed=42)"),
        ("GBT-4", 50, 5, "GBT Classifier (maxIter=50, maxDepth=5, stepSize=0.1, seed=42)")
      )

      for ((expId, maxIter, maxDepth, desc) <- gbtGrid) {
        println(f"\n>>> Running Experiment [$expId]: $desc ...")
        val gbt = new GBTClassifier()
          .setFeaturesCol("features")
          .setLabelCol("label")
          .setPredictionCol("prediction")
          .setRawPredictionCol("rawPrediction")
          .setProbabilityCol("probability")
          .setMaxIter(maxIter)
          .setMaxDepth(maxDepth)
          .setStepSize(0.1)
          .setSeed(42L)

        val t0 = System.nanoTime()
        val gbtModel = gbt.fit(trainDf)
        val trainDuration = (System.nanoTime() - t0) / 1e9

        val evalT0 = System.nanoTime()
        var predDf: DataFrame = null
        val experiment = try {
          predDf = gbtModel.transform(valDf).persist(StorageLevel.MEMORY_AND_DISK)
          val metrics = evaluateCandidate(
            predictionsDf = predDf,
            experimentId = expId,
            algorithm = "GBT Classifier",
            hyperparams = Map("maxIter" -> maxIter, "maxDepth" -> maxDepth, "stepSize" -> 0.1, "seed" -> 42L),
            rocEvaluator = rocAucEvaluator,
            prEvaluator = prAucEvaluator,
            trainTimeSec = trainDuration,
            model = gbtModel
          )
          val evalDuration = (System.nanoTime() - evalT0) / 1e9
          metrics.copy(evaluationTimeSec = evalDuration)
        } finally {
          if (predDf != null) {
            try { predDf.unpersist() } catch { case NonFatal(_) => () }
          }
        }

        printExperimentSummary(experiment)
        allExperiments += experiment
      }

      // -----------------------------------------------------------------
      // Step 6: Hyperparameter Comparison & Algorithm Winner Identification
      // Primary Selection Metric: Validation PR-AUC
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("5. HYPERPARAMETER TUNING COMPARISON TABLE (VALIDATION DATASET)                   ")
      println("=================================================================================")
      printHyperparameterComparisonTable(allExperiments.toSeq, valCount)

      val bestLR = allExperiments.filter(_.algorithm == "Logistic Regression").maxBy(_.prAuc)
      val bestRF = allExperiments.filter(_.algorithm == "Random Forest").maxBy(_.prAuc)
      val bestGBT = allExperiments.filter(_.algorithm == "GBT Classifier").maxBy(_.prAuc)
      val algorithmWinners = Seq(bestLR, bestRF, bestGBT)

      println("\n>>> Best Candidate Per Algorithm (Ranked by Validation PR-AUC):")
      println(f"  * Best Logistic Regression : [${bestLR.experimentId}] PR-AUC = ${bestLR.prAuc}%6.4f | F1 = ${bestLR.f1Score}%6.4f | Params: ${formatParams(bestLR.hyperparameters)}")
      println(f"  * Best Random Forest       : [${bestRF.experimentId}] PR-AUC = ${bestRF.prAuc}%6.4f | F1 = ${bestRF.f1Score}%6.4f | Params: ${formatParams(bestRF.hyperparameters)}")
      println(f"  * Best GBT Classifier      : [${bestGBT.experimentId}] PR-AUC = ${bestGBT.prAuc}%6.4f | F1 = ${bestGBT.f1Score}%6.4f | Params: ${formatParams(bestGBT.hyperparameters)}")

      // Overall champion across all algorithms
      val overallBest = algorithmWinners.maxBy(_.prAuc)
      println(f"\n>>> OVERALL WINNING MODEL: [${overallBest.experimentId}] ${overallBest.algorithm}")
      println(f"    Validation PR-AUC = ${overallBest.prAuc}%6.4f | F1 = ${overallBest.f1Score}%6.4f | ROC-AUC = ${overallBest.rocAuc}%6.4f")

      // -----------------------------------------------------------------
      // Step 7: Fraud Decision Threshold Analysis (0.10 to 0.90 step 0.05)
      // Conducted for the best candidate of each algorithm on validation data
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("6. FRAUD DECISION THRESHOLD ANALYSIS (PRECISION-RECALL TRADE-OFF)                ")
      println("=================================================================================")
      val thresholdGrid = (10 to 90 by 5).map(_ / 100.0) // 0.10, 0.15, ..., 0.90 (17 thresholds)

      val thresholdResultsMap = collection.mutable.LinkedHashMap[HyperparameterExperiment, (Seq[ThresholdMetric], ThresholdMetric, BoundaryAgreementReport)]()

      for (candidate <- algorithmWinners) {
        println(s"\n-----------------------------------------------------------------")
        println(s"Threshold Analysis for: [${candidate.experimentId}] ${candidate.algorithm}")
        println(s"-----------------------------------------------------------------")

        val (metricsList, optimalMetric, agreementReport) = evaluateThresholds(
          model = candidate.model,
          valDf = valDf,
          thresholds = thresholdGrid
        )

        thresholdResultsMap(candidate) = (metricsList, optimalMetric, agreementReport)
        printThresholdTable(candidate.experimentId, candidate.algorithm, metricsList, optimalMetric, agreementReport)
      }

      val (overallBestThresholdMetrics, overallBestOptThreshold, overallBestAgreement) = thresholdResultsMap(overallBest)

      println("\n=================================================================================")
      println("7. OVERALL MODEL SELECTION & OPTIMAL THRESHOLD SUMMARY                           ")
      println("=================================================================================")
      println(f"  * Overall Selected Model          : [${overallBest.experimentId}] ${overallBest.algorithm}")
      println(f"  * Selection Metric                : Validation PR-AUC = ${overallBest.prAuc}%6.4f (Area Under Precision-Recall)")
      println(f"  * Hyperparameters                 : ${formatParams(overallBest.hyperparameters)}")
      println(f"  * Default Model Prediction (argmax): Precision = ${overallBestAgreement.defaultMetrics.precision * 100.0}%5.2f%% | Recall = ${overallBestAgreement.defaultMetrics.recall * 100.0}%5.2f%% | F1 = ${overallBestAgreement.defaultMetrics.f1Score}%6.4f")
      println(f"  * Threshold 0.50 Rule (prob >= 0.5): Precision = ${overallBestAgreement.threshold050Metrics.precision * 100.0}%5.2f%% | Recall = ${overallBestAgreement.threshold050Metrics.recall * 100.0}%5.2f%% | F1 = ${overallBestAgreement.threshold050Metrics.f1Score}%6.4f")
      if (!overallBestAgreement.agrees) {
        println(f"  * Equality Boundary / Agreement   : Discrepancy on ${overallBestAgreement.totalDisagreements}%,d record(s) (${overallBestAgreement.boundaryDisagreements}%,d on exact 0.50 boundary). Reported separately.")
      } else {
        println("  * Equality Boundary / Agreement   : Identical measurements (zero boundary ties or disagreements).")
      }
      println(f"  * Optimal Val F1 Threshold        : ${overallBestOptThreshold.threshold}%4.2f (Selected using VALIDATION data only)")
      println(f"  * Tuned Threshold Performance     : Precision = ${overallBestOptThreshold.precision * 100.0}%5.2f%% | Recall = ${overallBestOptThreshold.recall * 100.0}%5.2f%% | F1 = ${overallBestOptThreshold.f1Score}%6.4f")
      val f1GainVsDefault = overallBestOptThreshold.f1Score - overallBestAgreement.defaultMetrics.f1Score
      val f1GainVsThresh50 = overallBestOptThreshold.f1Score - overallBestAgreement.threshold050Metrics.f1Score
      println(f"  * F1 Gain over Default Prediction : +$f1GainVsDefault%6.4f")
      println(f"  * F1 Gain over Threshold 0.50 Rule: +$f1GainVsThresh50%6.4f")
      println("=================================================================================")

      // -----------------------------------------------------------------
      // Step 8: Saving Models & Reports Safely
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("8. EXPORTING TUNED MODELS AND GENERATING REPORTS                                 ")
      println("=================================================================================")

      // Ensure output directories exist
      val modelsTunedDir = new File(modelsTunedBaseDir)
      if (!modelsTunedDir.exists()) modelsTunedDir.mkdirs()

      val reportsDir = new File(reportsBaseDir)
      if (!reportsDir.exists()) reportsDir.mkdirs()

      // Save best candidate model for each algorithm
      saveTunedModel(bestLR.model, s"$modelsTunedBaseDir/logistic_regression", s"Best Logistic Regression [${bestLR.experimentId}]")
      saveTunedModel(bestRF.model, s"$modelsTunedBaseDir/random_forest", s"Best Random Forest [${bestRF.experimentId}]")
      saveTunedModel(bestGBT.model, s"$modelsTunedBaseDir/gbt", s"Best GBT Classifier [${bestGBT.experimentId}]")

      // Save overall champion model
      saveTunedModel(overallBest.model, s"$modelsTunedBaseDir/best_overall_model", s"Overall Best Model [${overallBest.experimentId} - ${overallBest.algorithm}]")

      // Save Hyperparameter Comparison Report (refuses to overwrite if already exists)
      val hyperparamReportContent = generateHyperparameterReportText(allExperiments.toSeq, algorithmWinners, overallBest, valCount)
      val hyperparamReportFile = new File(reportsDir, "hyperparameter_tuning_report.txt")
      writeReportToFile(hyperparamReportFile, hyperparamReportContent)

      // Save Threshold Tuning Report (refuses to overwrite if already exists)
      val thresholdReportContent = generateThresholdReportText(thresholdResultsMap.toSeq, overallBest, overallBestOptThreshold, overallBestAgreement)
      val thresholdReportFile = new File(reportsDir, "threshold_tuning_report.txt")
      writeReportToFile(thresholdReportFile, thresholdReportContent)

      println("\n=================================================================================")
      println("  PHARMAGUARD MODEL TUNING COMPLETED SUCCESSFULLY                                ")
      println("=================================================================================")
      println(s"  * Models Directory   : $modelsTunedBaseDir/")
      println(s"  * Reports Directory  : $reportsBaseDir/")
      println(s"  * Test Dataset Status: Strictly isolated, held out, and unreferenced during tuning.")
      println("=================================================================================")

    } catch {
      case NonFatal(ex) =>
        hasError = true
        System.err.println(s"\n[ERROR] Exception encountered during model tuning: ${ex.getMessage}")
        ex.printStackTrace()
    } finally {
      // Cleanly unpersist all cached DataFrames and stop SparkSession
      if (trainDf != null) {
        try { trainDf.unpersist() } catch { case NonFatal(_) => () }
      }
      if (valDf != null) {
        try { valDf.unpersist() } catch { case NonFatal(_) => () }
      }
      spark.stop()
      println("\nSparkSession stopped cleanly.")
    }

    if (hasError) {
      System.exit(1)
    }
  }

  // ===========================================================================
  // EVALUATION & THRESHOLD ANALYSIS HELPER METHODS
  // ===========================================================================

  /**
   * Evaluates a candidate model's predictions using a single distributed Spark aggregation.
   * Completely avoids collecting the full dataset to the driver.
   */
  private def evaluateCandidate(
    predictionsDf: DataFrame,
    experimentId: String,
    algorithm: String,
    hyperparams: Map[String, Any],
    rocEvaluator: BinaryClassificationEvaluator,
    prEvaluator: BinaryClassificationEvaluator,
    trainTimeSec: Double,
    model: org.apache.spark.ml.Model[_]
  ): HyperparameterExperiment = {
    // Single-pass distributed confusion matrix calculation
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

    val accuracy = if (total > 0) (tp + tn).toDouble / total.toDouble else 0.0
    val precision = if (tp + fp > 0) tp.toDouble / (tp + fp).toDouble else 0.0
    val recall = if (tp + fn > 0) tp.toDouble / (tp + fn).toDouble else 0.0
    val f1 = if (precision + recall > 0.0) 2.0 * (precision * recall) / (precision + recall) else 0.0

    val rocAuc = rocEvaluator.evaluate(predictionsDf)
    val prAuc = prEvaluator.evaluate(predictionsDf)

    HyperparameterExperiment(
      experimentId = experimentId,
      algorithm = algorithm,
      hyperparameters = hyperparams,
      accuracy = accuracy,
      precision = precision,
      recall = recall,
      f1Score = f1,
      rocAuc = rocAuc,
      prAuc = prAuc,
      tp = tp,
      tn = tn,
      fp = fp,
      fn = fn,
      trainingTimeSec = trainTimeSec,
      evaluationTimeSec = 0.0,
      model = model
    )
  }

  /**
   * Evaluates decision thresholds from 0.10 to 0.90 in increments of 0.05.
   * Leverages a single distributed aggregation pass over the cached validation predictions
   * to compute all 17 confusion matrices simultaneously without driver collects.
   *
   * Also performs an explicit boundary agreement check between the model's built-in default prediction
   * (argmax) and the manual threshold rule (fraud_prob >= 0.50), isolating equality boundary ties.
   */
  private def evaluateThresholds(
    model: org.apache.spark.ml.Model[_],
    valDf: DataFrame,
    thresholds: Seq[Double]
  ): (Seq[ThresholdMetric], ThresholdMetric, BoundaryAgreementReport) = {
    // Extract fraud probability from probability Vector (index 1 = Fraud / positive class)
    // Strictly requires probability vector to be non-null and have exactly 2 elements.
    val extractFraudProb = udf((v: Vector) => {
      if (v == null) {
        throw new IllegalArgumentException("[FATAL] Probability vector is null during threshold evaluation.")
      }
      if (v.size != 2) {
        throw new IllegalArgumentException(
          s"[FATAL] Probability vector must contain exactly 2 elements for binary classification (found size: ${v.size})."
        )
      }
      v(1)
    })

    var probDf: DataFrame = null
    try {
      val rawPreds = model.asInstanceOf[org.apache.spark.ml.Transformer].transform(valDf)
      probDf = rawPreds
        .select(
          col("label"),
          col("prediction"),
          extractFraudProb(col("probability")).alias("fraud_prob")
        )
        .persist(StorageLevel.MEMORY_AND_DISK)

      // Construct aggregation expressions for all thresholds simultaneously
      val sweepAggExprs = thresholds.flatMap { t =>
        val key = f"${(t * 100).toInt}%02d"
        Seq(
          count(when(col("label") === 1.0 && col("fraud_prob") >= t, 1)).alias(s"tp_$key"),
          count(when(col("label") === 0.0 && col("fraud_prob") < t, 1)).alias(s"tn_$key"),
          count(when(col("label") === 0.0 && col("fraud_prob") >= t, 1)).alias(s"fp_$key"),
          count(when(col("label") === 1.0 && col("fraud_prob") < t, 1)).alias(s"fn_$key")
        )
      }

      // Comparison expressions: analyze default prediction vs manual rule (fraud_prob >= 0.50)
      val comparisonAggExprs = Seq(
        // Equality boundary: fraud_prob == 0.50 exactly
        count(when(col("fraud_prob") === 0.50, 1)).alias("exact_boundary_count"),
        // Equality boundary disagreement: fraud_prob == 0.50 but default argmax predicted 0.0
        count(when(col("fraud_prob") === 0.50 && col("prediction") === 0.0, 1)).alias("boundary_disagreement_count"),
        // Strict disagreements outside exact 0.50 boundary
        count(when(col("prediction") === 1.0 && col("fraud_prob") < 0.50, 1)).alias("pred1_prob_below"),
        count(when(col("prediction") === 0.0 && col("fraud_prob") > 0.50, 1)).alias("pred0_prob_above"),
        // Confusion matrix for model's built-in default prediction
        count(when(col("label") === 1.0 && col("prediction") === 1.0, 1)).alias("tp_default"),
        count(when(col("label") === 0.0 && col("prediction") === 0.0, 1)).alias("tn_default"),
        count(when(col("label") === 0.0 && col("prediction") === 1.0, 1)).alias("fp_default"),
        count(when(col("label") === 1.0 && col("prediction") === 0.0, 1)).alias("fn_default")
      )

      val allAggExprs = sweepAggExprs ++ comparisonAggExprs
      val row = probDf.select(allAggExprs: _*).head()

      val metrics = thresholds.map { t =>
        val key = f"${(t * 100).toInt}%02d"
        val tp = row.getAs[Long](s"tp_$key")
        val tn = row.getAs[Long](s"tn_$key")
        val fp = row.getAs[Long](s"fp_$key")
        val fn = row.getAs[Long](s"fn_$key")
        val total = tp + tn + fp + fn

        val precision = if (tp + fp > 0) tp.toDouble / (tp + fp).toDouble else 0.0
        val recall = if (tp + fn > 0) tp.toDouble / (tp + fn).toDouble else 0.0
        val f1 = if (precision + recall > 0.0) 2.0 * (precision * recall) / (precision + recall) else 0.0
        val accuracy = if (total > 0) (tp + tn).toDouble / total.toDouble else 0.0

        ThresholdMetric(
          threshold = t,
          precision = precision,
          recall = recall,
          f1Score = f1,
          accuracy = accuracy,
          tp = tp,
          tn = tn,
          fp = fp,
          fn = fn
        )
      }

      // Identify threshold that maximizes validation F1 score
      val optimalMetric = metrics.maxBy(_.f1Score)

      // Process default prediction vs threshold 0.50 comparison
      val exactBoundaryCount = row.getAs[Long]("exact_boundary_count")
      val boundaryDisagreements = row.getAs[Long]("boundary_disagreement_count")
      val pred1Below = row.getAs[Long]("pred1_prob_below")
      val pred0Above = row.getAs[Long]("pred0_prob_above")
      val strictDisagreements = pred1Below + pred0Above
      val totalDisagreements = boundaryDisagreements + strictDisagreements

      val tpDef = row.getAs[Long]("tp_default")
      val tnDef = row.getAs[Long]("tn_default")
      val fpDef = row.getAs[Long]("fp_default")
      val fnDef = row.getAs[Long]("fn_default")
      val totalDef = tpDef + tnDef + fpDef + fnDef

      val precDef = if (tpDef + fpDef > 0) tpDef.toDouble / (tpDef + fpDef).toDouble else 0.0
      val recDef = if (tpDef + fnDef > 0) tpDef.toDouble / (tpDef + fnDef).toDouble else 0.0
      val f1Def = if (precDef + recDef > 0.0) 2.0 * (precDef * recDef) / (precDef + recDef) else 0.0
      val accDef = if (totalDef > 0) (tpDef + tnDef).toDouble / totalDef.toDouble else 0.0

      val defaultMetrics = ThresholdMetric(
        threshold = 0.50,
        precision = precDef,
        recall = recDef,
        f1Score = f1Def,
        accuracy = accDef,
        tp = tpDef,
        tn = tnDef,
        fp = fpDef,
        fn = fnDef
      )

      val metric050 = metrics.find(m => math.abs(m.threshold - 0.50) < 1e-4).getOrElse(
        throw new IllegalStateException("[FATAL] Threshold 0.50 was not found in evaluation metrics.")
      )

      val agreementReport = BoundaryAgreementReport(
        exactBoundaryCount = exactBoundaryCount,
        totalDisagreements = totalDisagreements,
        boundaryDisagreements = boundaryDisagreements,
        strictDisagreements = strictDisagreements,
        defaultMetrics = defaultMetrics,
        threshold050Metrics = metric050,
        agrees = (totalDisagreements == 0L)
      )

      (metrics, optimalMetric, agreementReport)
    } finally {
      if (probDf != null) {
        try { probDf.unpersist() } catch { case NonFatal(_) => () }
      }
    }
  }

  // ===========================================================================
  // REPORTING & FORMATTING HELPER METHODS
  // ===========================================================================

  private def formatParams(params: Map[String, Any]): String = {
    params.map { case (k, v) => s"$k=$v" }.mkString(", ")
  }

  private def printExperimentSummary(e: HyperparameterExperiment): Unit = {
    println(f"   * PR-AUC (Primary): ${e.prAuc}%6.4f | ROC-AUC: ${e.rocAuc}%6.4f | F1: ${e.f1Score}%6.4f")
    println(f"   * Precision       : ${e.precision * 100.0}%5.2f%% | Recall: ${e.recall * 100.0}%5.2f%% | Accuracy: ${e.accuracy * 100.0}%5.2f%%")
    println(f"   * Confusion Matrix: TP=${e.tp}%,d, TN=${e.tn}%,d, FP=${e.fp}%,d, FN=${e.fn}%,d")
    println(f"   * Duration        : Train = ${e.trainingTimeSec}%5.2fs, Eval = ${e.evaluationTimeSec}%5.2fs")
  }

  private def printHyperparameterComparisonTable(experiments: Seq[HyperparameterExperiment], valCount: Long): Unit = {
    println(f"  ALL CANDIDATE EXPERIMENTS EVALUATED ON VALIDATION PARTITION ($valCount%,d RECORDS)")
    println("-" * 148)
    println(f" ${"Exp ID"}%-7s | ${"Algorithm"}%-20s | ${"Key Hyperparameters"}%-38s | ${"PR-AUC (★)"}%-10s | ${"ROC-AUC"}%-8s | ${"F1"}%-7s | ${"Recall"}%-8s | ${"Prec"}%-8s | ${"Train(s)"}%-8s")
    println("-" * 148)
    for (e <- experiments) {
      val paramsStr = formatParams(e.hyperparameters)
      println(f" ${e.experimentId}%-7s | ${e.algorithm}%-20s | $paramsStr%-38s | ${e.prAuc}%10.4f | ${e.rocAuc}%8.4f | ${e.f1Score}%7.4f | ${e.recall * 100.0}%7.2f%% | ${e.precision * 100.0}%7.2f%% | ${e.trainingTimeSec}%7.1fs")
    }
    println("-" * 148)
    println(" (★) PR-AUC is the primary model selection metric for pharmaceutical supply chain fraud detection.")
    println("=" * 148)
  }

  private def printThresholdTable(
    expId: String,
    algo: String,
    metricsList: Seq[ThresholdMetric],
    optimal: ThresholdMetric,
    agreement: BoundaryAgreementReport
  ): Unit = {
    println(f" Precision-Recall Trade-off Table: [$expId] $algo")
    println("-" * 115)
    println(f" ${"Threshold"}%-10s | ${"Precision"}%-10s | ${"Recall"}%-10s | ${"F1-Score"}%-10s | ${"Accuracy"}%-10s | ${"TP"}%-8s | ${"FP"}%-8s | ${"FN"}%-8s | ${"TN"}%-10s")
    println("-" * 115)
    for (m <- metricsList) {
      val marker = if (m.threshold == optimal.threshold) " <-- BEST F1" else if (math.abs(m.threshold - 0.50) < 1e-4) " <-- THRESHOLD 0.50 RULE" else ""
      println(f" ${m.threshold}%-10.2f | ${m.precision * 100.0}%8.2f%%  | ${m.recall * 100.0}%8.2f%%  | ${m.f1Score}%9.4f  | ${m.accuracy * 100.0}%8.2f%%  | ${m.tp}%-8d | ${m.fp}%-8d | ${m.fn}%-8d | ${m.tn}%-10d $marker")
    }
    println("-" * 115)
    println(f" Optimal Validation Threshold : ${optimal.threshold}%.2f (F1 = ${optimal.f1Score}%.4f, Precision = ${optimal.precision * 100.0}%.2f%%, Recall = ${optimal.recall * 100.0}%.2f%%)")

    // Explicit boundary agreement & equality check
    println(" Default Prediction vs Threshold 0.50 Rule Agreement Check:")
    println(f"  - Exact Equality Boundary (fraud_prob == 0.50)       : ${agreement.exactBoundaryCount}%,d record(s)")
    println(f"  - Total Disagreements [prediction != (prob >= 0.50)] : ${agreement.totalDisagreements}%,d record(s)")
    if (!agreement.agrees) {
      println(f"  - Boundary Disagreements (prob == 0.50, argmax -> 0) : ${agreement.boundaryDisagreements}%,d record(s)")
      println(f"  - Strict Disagreements (outside exact 0.50 boundary) : ${agreement.strictDisagreements}%,d record(s)")
      println(f"  - Model Default Prediction (argmax)                 : Prec = ${agreement.defaultMetrics.precision * 100.0}%5.2f%%, Rec = ${agreement.defaultMetrics.recall * 100.0}%5.2f%%, F1 = ${agreement.defaultMetrics.f1Score}%6.4f")
      println(f"  - Manual Threshold Rule (fraud_prob >= 0.50)         : Prec = ${agreement.threshold050Metrics.precision * 100.0}%5.2f%%, Rec = ${agreement.threshold050Metrics.recall * 100.0}%5.2f%%, F1 = ${agreement.threshold050Metrics.f1Score}%6.4f")
      println("  [NOTICE] Model default prediction and manual threshold rule differ; measurements are reported separately and not claimed identical.")
    } else {
      println("  [CONFIRMED] Model default prediction agrees completely with fraud_prob >= 0.50 rule across all validation records.")
    }
  }

  private def generateHyperparameterReportText(
    experiments: Seq[HyperparameterExperiment],
    winners: Seq[HyperparameterExperiment],
    overallBest: HyperparameterExperiment,
    valCount: Long
  ): String = {
    val sb = new StringBuilder()
    sb.append("====================================================================================================================\n")
    sb.append("  PHARMAGUARD: SYSTEMATIC HYPERPARAMETER TUNING REPORT (VALIDATION PARTITION)\n")
    sb.append("====================================================================================================================\n")
    sb.append(s"Generated Timestamp     : ${Instant.now().toString}\n")
    sb.append(s"Validation Record Count : $valCount records (strictly isolated from training)\n")
    sb.append("Primary Selection Metric: PR-AUC (Area Under Precision-Recall Curve)\n")
    sb.append("Methodology             : 12 controlled experiments across 3 algorithms with deterministic random seed 42L.\n")
    sb.append("--------------------------------------------------------------------------------------------------------------------\n\n")

    sb.append("1. ALL EXPERIMENT RESULTS (RANKED CHRONOLOGICALLY):\n")
    sb.append("-" * 148 + "\n")
    sb.append(f" ${"Exp ID"}%-7s | ${"Algorithm"}%-20s | ${"Hyperparameters"}%-38s | ${"PR-AUC (★)"}%-10s | ${"ROC-AUC"}%-8s | ${"F1"}%-7s | ${"Recall"}%-8s | ${"Precision"}%-9s | ${"Accuracy"}%-9s | ${"Train(s)"}%-8s\n")
    sb.append("-" * 148 + "\n")
    for (e <- experiments) {
      val params = formatParams(e.hyperparameters)
      sb.append(f" ${e.experimentId}%-7s | ${e.algorithm}%-20s | $params%-38s | ${e.prAuc}%10.4f | ${e.rocAuc}%8.4f | ${e.f1Score}%7.4f | ${e.recall * 100.0}%7.2f%% | ${e.precision * 100.0}%8.2f%% | ${e.accuracy * 100.0}%8.2f%% | ${e.trainingTimeSec}%7.1fs\n")
    }
    sb.append("-" * 148 + "\n\n")

    sb.append("2. BEST CANDIDATE PER ALGORITHM (SELECTED BY VALIDATION PR-AUC):\n")
    for (w <- winners) {
      sb.append(f"  * ${w.algorithm}%-20s: [${w.experimentId}] PR-AUC = ${w.prAuc}%6.4f | F1 = ${w.f1Score}%6.4f | ROC-AUC = ${w.rocAuc}%6.4f | Params: ${formatParams(w.hyperparameters)}\n")
    }
    sb.append("\n")

    sb.append("3. OVERALL WINNING MODEL SELECTION:\n")
    sb.append(f"  * Model Identifier  : [${overallBest.experimentId}] ${overallBest.algorithm}\n")
    sb.append(f"  * Validation PR-AUC : ${overallBest.prAuc}%6.4f (Superior imbalanced fraud detection capability)\n")
    sb.append(f"  * Validation ROC-AUC: ${overallBest.rocAuc}%6.4f\n")
    sb.append(f"  * Validation F1     : ${overallBest.f1Score}%6.4f (at default prediction)\n")
    sb.append(f"  * Hyperparameters   : ${formatParams(overallBest.hyperparameters)}\n")
    sb.append("  * Integrity Rule    : Held-out test partition was strictly isolated and NEVER accessed during tuning.\n")
    sb.append("====================================================================================================================\n")
    sb.toString()
  }

  private def generateThresholdReportText(
    results: Seq[(HyperparameterExperiment, (Seq[ThresholdMetric], ThresholdMetric, BoundaryAgreementReport))],
    overallBest: HyperparameterExperiment,
    overallBestOptThreshold: ThresholdMetric,
    overallBestAgreement: BoundaryAgreementReport
  ): String = {
    val sb = new StringBuilder()
    sb.append("====================================================================================================\n")
    sb.append("  PHARMAGUARD: FRAUD DECISION THRESHOLD TUNING REPORT (VALIDATION PARTITION)\n")
    sb.append("====================================================================================================\n")
    sb.append(s"Generated Timestamp     : ${Instant.now().toString}\n")
    sb.append("Threshold Sweep Range   : 0.10 to 0.90 in increments of 0.05 (17 evaluation points)\n")
    sb.append("Evaluation Dataset      : Validation dataset exclusively\n")
    sb.append("Optimization Criterion  : Maximum Validation F1-Score for Fraud (Positive Class = 1.0)\n")
    sb.append("====================================================================================================\n\n")

    for ((exp, (metrics, opt, agreement)) <- results) {
      sb.append(s"ALGORITHM: ${exp.algorithm} [${exp.experimentId}]\n")
      sb.append(s"Hyperparameters: ${formatParams(exp.hyperparameters)}\n")
      sb.append("-" * 115 + "\n")
      sb.append(f" ${"Threshold"}%-10s | ${"Precision"}%-10s | ${"Recall"}%-10s | ${"F1-Score"}%-10s | ${"Accuracy"}%-10s | ${"TP"}%-8s | ${"FP"}%-8s | ${"FN"}%-8s | ${"TN"}%-10s\n")
      sb.append("-" * 115 + "\n")
      for (m <- metrics) {
        val tag = if (m.threshold == opt.threshold) " <-- OPTIMAL F1" else if (math.abs(m.threshold - 0.50) < 1e-4) " <-- THRESHOLD 0.50 RULE" else ""
        sb.append(f" ${m.threshold}%-10.2f | ${m.precision * 100.0}%8.2f%%  | ${m.recall * 100.0}%8.2f%%  | ${m.f1Score}%9.4f  | ${m.accuracy * 100.0}%8.2f%%  | ${m.tp}%-8d | ${m.fp}%-8d | ${m.fn}%-8d | ${m.tn}%-10d $tag\n")
      }
      sb.append("-" * 115 + "\n")
      sb.append(f" Summary: Optimal Threshold = ${opt.threshold}%.2f yields F1 = ${opt.f1Score}%.4f (Recall = ${opt.recall * 100.0}%.2f%%, Precision = ${opt.precision * 100.0}%.2f%%)\n")
      sb.append(" Agreement & Equality Boundary Analysis (Default Prediction vs Threshold 0.50 Rule):\n")
      sb.append(f"  - Exact Equality Boundary (fraud_prob == 0.50)       : ${agreement.exactBoundaryCount}%,d record(s)\n")
      sb.append(f"  - Total Disagreements [prediction != (prob >= 0.50)] : ${agreement.totalDisagreements}%,d record(s)\n")
      if (!agreement.agrees) {
        sb.append(f"  - Boundary Disagreements (prob == 0.50, argmax -> 0) : ${agreement.boundaryDisagreements}%,d record(s)\n")
        sb.append(f"  - Strict Disagreements (outside exact 0.50 boundary) : ${agreement.strictDisagreements}%,d record(s)\n")
        sb.append(f"  - Model Default Prediction (argmax)                 : Prec = ${agreement.defaultMetrics.precision * 100.0}%5.2f%%, Rec = ${agreement.defaultMetrics.recall * 100.0}%5.2f%%, F1 = ${agreement.defaultMetrics.f1Score}%6.4f\n")
        sb.append(f"  - Manual Threshold Rule (fraud_prob >= 0.50)         : Prec = ${agreement.threshold050Metrics.precision * 100.0}%5.2f%%, Rec = ${agreement.threshold050Metrics.recall * 100.0}%5.2f%%, F1 = ${agreement.threshold050Metrics.f1Score}%6.4f\n")
        sb.append("  [NOTICE] Model default prediction and manual threshold rule differ; measurements are reported separately and not claimed identical.\n\n")
      } else {
        sb.append("  [CONFIRMED] Model default prediction agrees completely with fraud_prob >= 0.50 rule across all records.\n\n")
      }
    }

    sb.append("====================================================================================================\n")
    sb.append("RECOMMENDED OPERATIONAL THRESHOLD FOR OVERALL CHAMPION MODEL:\n")
    sb.append(f"  * Champion Model                 : [${overallBest.experimentId}] ${overallBest.algorithm}\n")
    sb.append(f"  * Default Prediction (argmax)    : F1 = ${overallBestAgreement.defaultMetrics.f1Score}%6.4f (Precision = ${overallBestAgreement.defaultMetrics.precision * 100.0}%5.2f%%, Recall = ${overallBestAgreement.defaultMetrics.recall * 100.0}%5.2f%%)\n")
    sb.append(f"  * Threshold 0.50 Rule            : F1 = ${overallBestAgreement.threshold050Metrics.f1Score}%6.4f (Precision = ${overallBestAgreement.threshold050Metrics.precision * 100.0}%5.2f%%, Recall = ${overallBestAgreement.threshold050Metrics.recall * 100.0}%5.2f%%)\n")
    if (!overallBestAgreement.agrees) {
      sb.append(f"  * Boundary Discrepancy           : ${overallBestAgreement.totalDisagreements}%,d records differ (${overallBestAgreement.boundaryDisagreements}%,d on exact 0.50 boundary).\n")
    } else {
      sb.append("  * Boundary Discrepancy           : None (default prediction and threshold 0.50 rule agree perfectly).\n")
    }
    sb.append(f"  * Optimal Threshold (${overallBestOptThreshold.threshold}%4.2f)       : F1 = ${overallBestOptThreshold.f1Score}%6.4f (Precision = ${overallBestOptThreshold.precision * 100.0}%5.2f%%, Recall = ${overallBestOptThreshold.recall * 100.0}%5.2f%%)\n")
    val f1GainDefault = overallBestOptThreshold.f1Score - overallBestAgreement.defaultMetrics.f1Score
    val f1GainThresh = overallBestOptThreshold.f1Score - overallBestAgreement.threshold050Metrics.f1Score
    sb.append(f"  * F1 Gain vs Default Prediction  : +$f1GainDefault%6.4f\n")
    sb.append(f"  * F1 Gain vs Threshold 0.50 Rule : +$f1GainThresh%6.4f\n")
    sb.append("  * Methodological Notice          : This threshold was determined using validation data exclusively.\n")
    sb.append("====================================================================================================\n")
    sb.toString()
  }

  /** Safely saves a model instance only if destination directory does not exist */
  private def saveTunedModel(model: org.apache.spark.ml.Model[_], path: String, modelName: String): Unit = {
    val targetDir = new File(path)
    if (targetDir.exists()) {
      println(s" [WARN] Directory '$path' already exists. Preserving existing model and skipping save to prevent overwrite.")
    } else {
      model match {
        case lr: LogisticRegressionModel => lr.save(path)
        case rf: RandomForestClassificationModel => rf.save(path)
        case gbt: GBTClassificationModel => gbt.save(path)
        case other => throw new IllegalArgumentException(s"Unsupported model type: ${other.getClass.getName}")
      }
      println(s" [INFO] $modelName successfully saved to: $path")
    }
  }

  /** Writes report string to file safely; strictly refuses to overwrite existing reports */
  private def writeReportToFile(file: File, content: String): Unit = {
    if (file.exists()) {
      throw new IllegalStateException(
        s"[FATAL] Report file already exists at: ${file.getAbsolutePath}. " +
        "Refusing to overwrite existing report to preserve audit records."
      )
    }
    val parent = file.getParentFile
    if (parent != null && !parent.exists()) {
      parent.mkdirs()
    }
    val writer = new PrintWriter(file, "UTF-8")
    try {
      writer.write(content)
    } finally {
      writer.close()
    }
    println(s" [REPORT GENERATED] Saved to: ${file.getPath}")
  }
}
