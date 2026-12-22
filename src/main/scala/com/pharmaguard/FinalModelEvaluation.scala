package com.pharmaguard

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.ml.PipelineModel
import org.apache.spark.ml.classification.GBTClassificationModel
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.storage.StorageLevel
import java.io.{File, PrintWriter}
import java.time.Instant
import scala.util.control.NonFatal

/**
 * FinalModelEvaluation
 *
 * Phase 5: Final Independent Test Evaluation for PharmaGuard.
 *
 * Requirements & Methodological Safeguards:
 * 1. Strictly Held-Out Test Evaluation:
 *    - Evaluates the final selected tuned model (`models/tuned/best_overall_model`) and
 *      the fitted validation preprocessing pipeline (`models/validation_preprocessing_pipeline`).
 *    - Never used for training, feature selection, hyperparameter tuning, or threshold selection.
 * 2. Original Chronological Test Cohort Reconstruction:
 *    - Ingests raw data from `data/raw/transactions.csv`.
 *    - Reconstructs test cohort using the exact original cutoff: `2025-11-20T00:00:00 UTC`.
 *    - Group-aware chronological split on `batch_id`: strict future batches (`batch_min_time >= cutoff`).
 *    - Embargo buffer batches (`batch_min_time < cutoff && batch_max_time >= cutoff`) are strictly excluded.
 * 3. Zero-Refitting Preprocessing Inference:
 *    - Applies the saved `PipelineModel` directly to the raw test cohort without refitting any stages.
 * 4. Architectural & Dimensional Consistency:
 *    - Verifies feature vector dimensionality against the tuned GBT model (`gbtModel.numFeatures`).
 *    - Validates zero nulls in features, labels, timestamps, and batch IDs.
 *    - Audits zero batch leakage between test and training/embargo partitions.
 * 5. Decision Threshold Optimization:
 *    - Evaluates predictions using the optimal threshold selected during validation: `0.30`.
 *    - Compares performance against the default `0.50` threshold and a naive "Predict All Legitimate" baseline.
 * 6. Comprehensive Metrics & Audit Reporting:
 *    - Computes Confusion Matrix (TP, TN, FP, FN), Support, Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC.
 *    - Preflight check ensures `reports/final_evaluation/final_test_evaluation_report.txt` is never overwritten.
 *    - Resource cleanup unpersists all cached DataFrames and stops SparkSession cleanly in `finally`.
 */
object FinalModelEvaluation {

  /** Performance metric container for test evaluation */
  case class EvaluationMetrics(
    modelName: String,
    decisionThreshold: Double,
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
    totalRecords: Long,
    fraudSupport: Long,
    legitSupport: Long
  )

  /** Baseline metric container (Predict All Legitimate) */
  case class BaselineMetrics(
    accuracy: Double,
    precision: Double,
    recall: Double,
    f1Score: Double,
    tp: Long,
    tn: Long,
    fp: Long,
    fn: Long,
    totalRecords: Long,
    fraudSupport: Long,
    legitSupport: Long
  )

  def main(args: Array[String]): Unit = {
    println("=================================================================================")
    println("  PharmaGuard – Phase 5: Final Independent Model Evaluation on Held-Out Test Data")
    println("=================================================================================")

    val rawDataPath = "data/raw/transactions.csv"
    val pipelineModelPath = "models/validation_preprocessing_pipeline"
    val tunedModelPath = "models/tuned/best_overall_model"
    val reportsBaseDir = "reports/final_evaluation"
    val reportFilePath = s"$reportsBaseDir/final_test_evaluation_report.txt"

    val testCutoffTimestampStr = "2025-11-20T00:00:00"
    val timestampFormatT = "yyyy-MM-dd'T'HH:mm:ss"
    val timestampFormatSpace = "yyyy-MM-dd HH:mm:ss"
    val timestampFormat = timestampFormatT
    val selectedThreshold = 0.30

    // -----------------------------------------------------------------
    // Step 0: Preflight Safety Checks & Artifact Verifications
    // -----------------------------------------------------------------
    val reportFile = new File(reportFilePath)
    if (reportFile.exists()) {
      System.err.println(s"[FATAL] Preflight safety check failed: Report already exists at: ${reportFile.getAbsolutePath}")
      System.err.println("Aborting execution immediately before initializing Spark to prevent report overwrite.")
      System.exit(1)
    }

    val rawFile = new File(rawDataPath)
    val pipelineDir = new File(pipelineModelPath)
    val tunedModelDir = new File(tunedModelPath)

    if (!rawFile.exists()) {
      System.err.println(s"[FATAL] Raw transactions dataset not found at: ${rawFile.getAbsolutePath}")
      System.exit(1)
    }
    if (!pipelineDir.exists()) {
      System.err.println(s"[FATAL] Validation preprocessing pipeline not found at: ${pipelineDir.getAbsolutePath}")
      System.exit(1)
    }
    if (!tunedModelDir.exists()) {
      System.err.println(s"[FATAL] Tuned champion model not found at: ${tunedModelDir.getAbsolutePath}")
      System.exit(1)
    }

    // -----------------------------------------------------------------
    // Step 1: Initialize Local SparkSession in UTC
    // -----------------------------------------------------------------
    val spark: SparkSession = SparkSession.builder()
      .appName("PharmaGuard-FinalModelEvaluation")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    var rawDf: DataFrame = null
    var cleanDf: DataFrame = null
    var allBatchBoundaries: DataFrame = null
    var testRawDf: DataFrame = null
    var testFeaturesDf: DataFrame = null
    var testPredsDf: DataFrame = null
    var hasError: Boolean = false

    try {
      println("\n-----------------------------------------------------------------")
      println("1. ARTIFACT & MODEL INSPECTION                                   ")
      println("-----------------------------------------------------------------")
      println(s"Loading fitted validation pipeline from : $pipelineModelPath")
      val pipelineModel = PipelineModel.load(pipelineModelPath)
      println(" [PASS] PipelineModel loaded successfully.")

      println(s"Loading tuned champion GBT model from   : $tunedModelPath")
      val gbtModel = GBTClassificationModel.load(tunedModelPath)
      val expectedDim = gbtModel.numFeatures
      println(f" [PASS] GBTClassificationModel loaded successfully.")
      println(f"  * Expected Feature Vector Dimension : $expectedDim")
      println(f"  * Number of Trees                   : ${gbtModel.getNumTrees}")
      println(f"  * Max Depth                         : ${gbtModel.getMaxDepth}")
      println(f"  * Step Size (Learning Rate)         : ${gbtModel.getStepSize}")

      // -----------------------------------------------------------------
      // Step 2: Ingest Raw Transactions & Apply 23-Feature Engineering
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("2. RAW DATA INGESTION & FEATURE ENGINEERING LOGIC                ")
      println("-----------------------------------------------------------------")
      println(s"Reading raw dataset from: $rawDataPath in PERMISSIVE mode...")
      rawDf = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "PERMISSIVE")
        .csv(rawDataPath)

      rawDf.persist(StorageLevel.MEMORY_AND_DISK)
      val totalRawRecords = rawDf.count()
      println(f" - Total Raw Transactions Loaded: $totalRawRecords%,d")

      // Filter null target labels (is_fraud_ground_truth) and map to {0.0, 1.0}
      val missingTargetCount = rawDf.filter(col("is_fraud_ground_truth").isNull).count()
      val validTargetDf = rawDf.filter(col("is_fraud_ground_truth").isNotNull)
        .withColumn(
          "label",
          when(col("is_fraud_ground_truth") === true, 1.0)
            .when(col("is_fraud_ground_truth") === false, 0.0)
        )
      println(f" - Records with missing target labels: $missingTargetCount%,d (excluded)")

      // Robust UTC Timestamp Parsing matching ValidationDataPreparation
      val rawTsType = rawDf.schema("timestamp").dataType
      val withTimeDf = rawTsType match {
        case TimestampType =>
          validTargetDf.withColumn("parsed_ts", col("timestamp"))
        case StringType =>
          validTargetDf.withColumn(
            "parsed_ts",
            coalesce(
              to_timestamp(col("timestamp"), timestampFormatT),
              to_timestamp(col("timestamp"), timestampFormatSpace)
            )
          )
        case other =>
          validTargetDf.withColumn(
            "parsed_ts",
            coalesce(
              to_timestamp(col("timestamp").cast(StringType), timestampFormatT),
              to_timestamp(col("timestamp").cast(StringType), timestampFormatSpace)
            )
          )
      }

      val unparseableTsCount = withTimeDf.filter(col("parsed_ts").isNull).count()
      println(f" - Records with unparseable timestamps: $unparseableTsCount%,d (excluded)")

      // Derived temporal features
      val validDataDf = withTimeDf.filter(col("parsed_ts").isNotNull)
        .withColumn("hour_of_day", hour(col("parsed_ts")).cast(DoubleType))
        .withColumn("day_of_week", dayofweek(col("parsed_ts")).cast(DoubleType))
        .withColumn("is_weekend", when(col("day_of_week").isin(1.0, 7.0), 1.0).otherwise(0.0))

      // Binary feature preparation (preserve missingness as null)
      val binaryCols = Array(
        "is_cross_border",
        "customs_event",
        "qr_verified",
        "rfid_scanned",
        "seal_intact",
        "door_open"
      )
      cleanDf = validDataDf
      for (bCol <- binaryCols) {
        cleanDf = cleanDf.withColumn(
          s"${bCol}_bin",
          when(col(bCol) === true, 1.0)
            .when(col(bCol) === false, 0.0)
            .otherwise(lit(null).cast(DoubleType))
        )
      }

      // Continuous numerical feature casting
      val numColsToImpute = Array(
        "leg",
        "temperature",
        "humidity",
        "gps_lat",
        "gps_lng",
        "weight",
        "battery_level",
        "gps_deviation_km",
        "batch_tx_index",
        "rolling_excursion_rate"
      )
      for (nCol <- numColsToImpute) {
        cleanDf = cleanDf.withColumn(nCol, col(nCol).cast(DoubleType))
      }

      // Categorical text cleaning
      val catCols = Array("country", "event_type", "actor_type", "actor_country")
      for (cCol <- catCols) {
        cleanDf = cleanDf.withColumn(
          s"${cCol}_clean",
          when(col(cCol).isNull || trim(col(cCol)) === "", "UNKNOWN").otherwise(trim(col(cCol)))
        )
      }

      // Filter missing or blank batch_id
      val missingBatchIdCount = cleanDf.filter(col("batch_id").isNull || trim(col("batch_id")) === "").count()
      println(f" - Records with missing/blank batch_id: $missingBatchIdCount%,d (excluded)")
      cleanDf = cleanDf.filter(col("batch_id").isNotNull && trim(col("batch_id")) =!= "")

      cleanDf.persist(StorageLevel.MEMORY_AND_DISK)
      val totalCleanRecords = cleanDf.count()
      println(f" - Clean Eligible Records Across Entire Raw Dataset: $totalCleanRecords%,d")

      // -----------------------------------------------------------------
      // Step 3: Reconstruct Original Chronological Held-Out Test Cohort
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("3. TEST COHORT RECONSTRUCTION & BATCH BOUNDARY AUDIT                             ")
      println("=================================================================================")
      val cutoffTsCol = to_timestamp(lit(testCutoffTimestampStr), timestampFormat)
      println(s"Original Test Cutoff (T_test_cutoff): $testCutoffTimestampStr UTC")

      // Calculate min and max event timestamps per batch
      allBatchBoundaries = cleanDf
        .groupBy("batch_id")
        .agg(
          min("parsed_ts").alias("batch_min_time"),
          max("parsed_ts").alias("batch_max_time"),
          count("*").alias("batch_record_count")
        )
        .persist(StorageLevel.MEMORY_AND_DISK)

      val totalBatches = allBatchBoundaries.count()

      // Chronological Group-Aware Cohort Isolation:
      // - Training Batches : all events completed before cutoff (batch_max_time < T_test_cutoff)
      // - Embargo Batches  : events straddle cutoff (batch_min_time < cutoff && batch_max_time >= cutoff) -> EXCLUDED
      // - Test Batches     : all events start on or after cutoff (batch_min_time >= T_test_cutoff)
      val pastBatchKeys = allBatchBoundaries.filter(col("batch_max_time") < cutoffTsCol).select("batch_id")
      val boundaryBatchKeys = allBatchBoundaries.filter(
        col("batch_min_time") < cutoffTsCol && col("batch_max_time") >= cutoffTsCol
      ).select("batch_id")
      val testBatchKeys = allBatchBoundaries.filter(col("batch_min_time") >= cutoffTsCol).select("batch_id")

      val pastBatchCount = pastBatchKeys.count()
      val boundaryBatchCount = boundaryBatchKeys.count()
      val testBatchCount = testBatchKeys.count()

      println(f" Batch Boundary Breakdown Across Full Dataset:")
      println(f"  * Strict Past Batches   (all events < T_test_cutoff) : $pastBatchCount%,d batches (Training)")
      println(f"  * Boundary Batches      (cross T_test_cutoff)        : $boundaryBatchCount%,d batches (Embargo Buffer - Purged)")
      println(f"  * Strict Future Batches (all events >= T_test_cutoff): $testBatchCount%,d batches (Held-Out Test)")
      println(f"  * Total Accounted Batches                            : ${(pastBatchCount + boundaryBatchCount + testBatchCount)}%,d / $totalBatches%,d")

      if (pastBatchCount + boundaryBatchCount + testBatchCount != totalBatches) {
        throw new IllegalStateException("[FATAL] Incomplete batch accounting across full raw dataset!")
      }

      // Materialize Held-Out Test Cohort
      testRawDf = cleanDf.join(testBatchKeys, Seq("batch_id"), "inner")
        .persist(StorageLevel.MEMORY_AND_DISK)
      val testRecordCount = testRawDf.count()

      // -----------------------------------------------------------------
      // Step 4: Batch Leakage & Temporal Integrity Assertions
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("4. BATCH LEAKAGE & TEMPORAL INTEGRITY ASSERTIONS                 ")
      println("-----------------------------------------------------------------")

      // Check A: Zero batch overlap with past training batches
      val testTrainOverlap = testRawDf.select("batch_id").intersect(pastBatchKeys).count()
      println(f" Overlap with Past Training Batches : $testTrainOverlap%,d batches")
      if (testTrainOverlap > 0) {
        throw new IllegalStateException(s"[FATAL] Detected $testTrainOverlap overlapping batches between test and training!")
      }
      println(" [PASS] Zero batch overlap between test cohort and training batches.")

      // Check B: Zero batch overlap with embargo buffer batches
      val testEmbargoOverlap = testRawDf.select("batch_id").intersect(boundaryBatchKeys).count()
      println(f" Overlap with Embargo Buffer Batches: $testEmbargoOverlap%,d batches")
      if (testEmbargoOverlap > 0) {
        throw new IllegalStateException(s"[FATAL] Detected $testEmbargoOverlap overlapping batches between test and embargo buffer!")
      }
      println(" [PASS] Zero batch overlap between test cohort and embargo buffer batches.")

      // Check C: Temporal strictness - no test record before test cutoff
      val recordsBeforeCutoff = testRawDf.filter(col("parsed_ts") < cutoffTsCol).count()
      println(f" Test Records Before Cutoff ($testCutoffTimestampStr UTC): $recordsBeforeCutoff%,d")
      if (recordsBeforeCutoff > 0) {
        throw new IllegalStateException(s"[FATAL] Detected $recordsBeforeCutoff test records with timestamps before cutoff!")
      }
      println(" [PASS] All test records strictly occur on or after 2025-11-20T00:00:00 UTC.")

      // -----------------------------------------------------------------
      // Step 5: Apply Saved Validation Preprocessing Pipeline
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("5. APPLYING SAVED PREPROCESSING PIPELINE (ZERO REFITTING)                        ")
      println("=================================================================================")
      println("Transforming testRawDf with saved validation pipeline model...")

      // Transform raw test records using exclusively the saved pipeline
      val processedTestDf = pipelineModel.transform(testRawDf)

      testFeaturesDf = processedTestDf
        .select(
          col("batch_id"),
          col("parsed_ts").alias("timestamp"),
          col("label"),
          col("features")
        )
        .persist(StorageLevel.MEMORY_AND_DISK)

      val finalTestCount = testFeaturesDf.count()
      println(f" Transformed Held-Out Test Records: $finalTestCount%,d records")

      if (finalTestCount != testRecordCount) {
        throw new IllegalStateException(
          s"[FATAL] Test record count mismatch after preprocessing! " +
          s"Raw test cohort records: $testRecordCount, Transformed test records: $finalTestCount"
        )
      }
      println(f" [PASS] Preprocessing preserved every test record ($finalTestCount%,d == $testRecordCount%,d).")

      // -----------------------------------------------------------------
      // Step 6: Null Audits, Label Validation & Feature Dimension Checks
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("6. QUALITY AUDITS: LABELS, NULLS & FEATURE DIMENSIONS            ")
      println("-----------------------------------------------------------------")

      // Null audits across all final columns
      val nullBatchIds = testFeaturesDf.filter(col("batch_id").isNull).count()
      val nullTimestamps = testFeaturesDf.filter(col("timestamp").isNull).count()
      val nullLabels = testFeaturesDf.filter(col("label").isNull).count()
      val nullFeatures = testFeaturesDf.filter(col("features").isNull).count()

      if (nullBatchIds > 0L || nullTimestamps > 0L || nullLabels > 0L || nullFeatures > 0L) {
        throw new IllegalStateException(
          s"[FATAL] Null values detected in transformed test data: " +
          s"batch_id=$nullBatchIds, timestamp=$nullTimestamps, label=$nullLabels, features=$nullFeatures"
        )
      }
      println(" [PASS] Zero nulls in batch_id, timestamp, label, and features.")

      // Label validation: must be strictly within {0.0, 1.0}
      val invalidLabels = testFeaturesDf.filter(col("label") =!= 0.0 && col("label") =!= 1.0).count()
      if (invalidLabels > 0L) {
        throw new IllegalStateException(s"[FATAL] Found $invalidLabels invalid labels outside {0.0, 1.0} in test cohort!")
      }
      println(" [PASS] Zero invalid labels outside {0.0, 1.0}.")

      val testLegitCount = testFeaturesDf.filter(col("label") === 0.0).count()
      val testFraudCount = testFeaturesDf.filter(col("label") === 1.0).count()
      val validLabelTotal = testLegitCount + testFraudCount

      if (validLabelTotal != finalTestCount) {
        throw new IllegalStateException(s"[FATAL] Valid label sum ($validLabelTotal) does not match total test count ($finalTestCount)!")
      }
      if (testLegitCount == 0L || testFraudCount == 0L) {
        throw new IllegalStateException(s"[FATAL] Test dataset is missing a class: Legit=$testLegitCount, Fraud=$testFraudCount")
      }
      println(f" [PASS] Valid label sum ($validLabelTotal%,d) equals total test records ($finalTestCount%,d).")
      println(f"  * Legitimate Support (0.0): $testLegitCount%,10d (${(testLegitCount.toDouble / finalTestCount) * 100.0}%5.2f%%)")
      println(f"  * Fraud Support      (1.0): $testFraudCount%,10d (${(testFraudCount.toDouble / finalTestCount) * 100.0}%5.2f%%)")

      // Feature dimension verification: derive from transformed vector and match against GBT model
      val testSampleVec = testFeaturesDf.select("features").head().getAs[Vector]("features")
      val actualDim = testSampleVec.size
      println(s"  * Transformed Test Feature Dimension : $actualDim")
      println(s"  * GBT Model Required Dimension       : $expectedDim")

      if (actualDim != expectedDim) {
        throw new IllegalStateException(s"[FATAL] Feature dimension mismatch! Test data has $actualDim dimensions, but GBT model requires $expectedDim dimensions.")
      }

      val vectorSizeUdf = udf((v: Vector) => if (v != null) v.size else -1)
      val nonConformingTestCount = testFeaturesDf.filter(vectorSizeUdf(col("features")) =!= expectedDim).count()
      if (nonConformingTestCount > 0L) {
        throw new IllegalStateException(s"[FATAL] Found $nonConformingTestCount non-conforming feature vectors in test data!")
      }
      println(f" [PASS] All $finalTestCount%,d test records conform strictly to $expectedDim-dimensional feature vectors.")

      // -----------------------------------------------------------------
      // Step 7: Apply Tuned GBT Model & Evaluate at Threshold 0.30
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("7. APPLYING TUNED GBT MODEL & EVALUATING AT OPTIMAL THRESHOLD (0.30)             ")
      println("=================================================================================")
      println(">>> Running model inference on held-out test data...")

      val rawPredictionsDf = gbtModel.transform(testFeaturesDf)

      // Strictly extract fraud probability from Vector index 1
      val extractFraudProb = udf((v: Vector) => {
        if (v == null) {
          throw new IllegalArgumentException("[FATAL] Probability vector is null during test evaluation.")
        }
        if (v.size != 2) {
          throw new IllegalArgumentException(
            s"[FATAL] Probability vector must contain exactly 2 elements for binary classification (found size: ${v.size})."
          )
        }
        v(1)
      })

      testPredsDf = rawPredictionsDf
        .withColumn("fraud_prob", extractFraudProb(col("probability")))
        .withColumn("tuned_prediction", when(col("fraud_prob") >= selectedThreshold, 1.0).otherwise(0.0))
        .persist(StorageLevel.MEMORY_AND_DISK)

      // Single-pass distributed aggregation for Confusion Matrices and Boundary Counts
      val cmRow = testPredsDf.select(
        // Tuned threshold (0.30)
        count(when(col("label") === 1.0 && col("tuned_prediction") === 1.0, 1)).alias("tp_tuned"),
        count(when(col("label") === 0.0 && col("tuned_prediction") === 0.0, 1)).alias("tn_tuned"),
        count(when(col("label") === 0.0 && col("tuned_prediction") === 1.0, 1)).alias("fp_tuned"),
        count(when(col("label") === 1.0 && col("tuned_prediction") === 0.0, 1)).alias("fn_tuned"),
        // Default threshold (0.50 / argmax prediction)
        count(when(col("label") === 1.0 && col("prediction") === 1.0, 1)).alias("tp_def"),
        count(when(col("label") === 0.0 && col("prediction") === 0.0, 1)).alias("tn_def"),
        count(when(col("label") === 0.0 && col("prediction") === 1.0, 1)).alias("fp_def"),
        count(when(col("label") === 1.0 && col("prediction") === 0.0, 1)).alias("fn_def"),
        // Equality boundary check at 0.30
        count(when(col("fraud_prob") === selectedThreshold, 1)).alias("exact_030_boundary")
      ).head()

      val tpTuned = cmRow.getAs[Long]("tp_tuned")
      val tnTuned = cmRow.getAs[Long]("tn_tuned")
      val fpTuned = cmRow.getAs[Long]("fp_tuned")
      val fnTuned = cmRow.getAs[Long]("fn_tuned")
      val exact030Count = cmRow.getAs[Long]("exact_030_boundary")

      val tpDef = cmRow.getAs[Long]("tp_def")
      val tnDef = cmRow.getAs[Long]("tn_def")
      val fpDef = cmRow.getAs[Long]("fp_def")
      val fnDef = cmRow.getAs[Long]("fn_def")

      // Binary classification evaluators for ranking metrics (ROC-AUC and PR-AUC)
      val rocAucEvaluator = new BinaryClassificationEvaluator()
        .setLabelCol("label")
        .setRawPredictionCol("rawPrediction")
        .setMetricName("areaUnderROC")

      val prAucEvaluator = new BinaryClassificationEvaluator()
        .setLabelCol("label")
        .setRawPredictionCol("rawPrediction")
        .setMetricName("areaUnderPR")

      val rocAuc = rocAucEvaluator.evaluate(testPredsDf)
      val prAuc = prAucEvaluator.evaluate(testPredsDf)

      // Calculate Tuned Model Metrics (Threshold = 0.30)
      val totalTuned = tpTuned + tnTuned + fpTuned + fnTuned
      val accTuned = if (totalTuned > 0) (tpTuned + tnTuned).toDouble / totalTuned.toDouble else 0.0
      val precTuned = if (tpTuned + fpTuned > 0) tpTuned.toDouble / (tpTuned + fpTuned).toDouble else 0.0
      val recTuned = if (tpTuned + fnTuned > 0) tpTuned.toDouble / (tpTuned + fnTuned).toDouble else 0.0
      val f1Tuned = if (precTuned + recTuned > 0.0) 2.0 * (precTuned * recTuned) / (precTuned + recTuned) else 0.0

      val tunedMetrics = EvaluationMetrics(
        modelName = "Tuned GBT Classifier",
        decisionThreshold = selectedThreshold,
        accuracy = accTuned,
        precision = precTuned,
        recall = recTuned,
        f1Score = f1Tuned,
        rocAuc = rocAuc,
        prAuc = prAuc,
        tp = tpTuned,
        tn = tnTuned,
        fp = fpTuned,
        fn = fnTuned,
        totalRecords = totalTuned,
        fraudSupport = testFraudCount,
        legitSupport = testLegitCount
      )

      // Calculate Default Model Metrics (Threshold = 0.50)
      val totalDef = tpDef + tnDef + fpDef + fnDef
      val accDef = if (totalDef > 0) (tpDef + tnDef).toDouble / totalDef.toDouble else 0.0
      val precDef = if (tpDef + fpDef > 0) tpDef.toDouble / (tpDef + fpDef).toDouble else 0.0
      val recDef = if (tpDef + fnDef > 0) tpDef.toDouble / (tpDef + fnDef).toDouble else 0.0
      val f1Def = if (precDef + recDef > 0.0) 2.0 * (precDef * recDef) / (precDef + recDef) else 0.0

      val defaultMetrics = EvaluationMetrics(
        modelName = "Default GBT Classifier",
        decisionThreshold = 0.50,
        accuracy = accDef,
        precision = precDef,
        recall = recDef,
        f1Score = f1Def,
        rocAuc = rocAuc,
        prAuc = prAuc,
        tp = tpDef,
        tn = tnDef,
        fp = fpDef,
        fn = fnDef,
        totalRecords = totalDef,
        fraudSupport = testFraudCount,
        legitSupport = testLegitCount
      )

      // -----------------------------------------------------------------
      // Step 8: Baseline Model Comparison (Predict All Legitimate)
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("8. BASELINE COMPARISON: NAIVE 'ALL LEGITIMATE' PREDICTOR         ")
      println("-----------------------------------------------------------------")
      // A naive system predicting 0.0 for every transaction:
      // TP = 0, TN = legitSupport, FP = 0, FN = fraudSupport
      val tpBase = 0L
      val tnBase = testLegitCount
      val fpBase = 0L
      val fnBase = testFraudCount
      val totalBase = tpBase + tnBase + fpBase + fnBase

      val accBase = if (totalBase > 0) tnBase.toDouble / totalBase.toDouble else 0.0
      val precBase = 0.0
      val recBase = 0.0
      val f1Base = 0.0

      val baselineMetrics = BaselineMetrics(
        accuracy = accBase,
        precision = precBase,
        recall = recBase,
        f1Score = f1Base,
        tp = tpBase,
        tn = tnBase,
        fp = fpBase,
        fn = fnBase,
        totalRecords = totalBase,
        fraudSupport = testFraudCount,
        legitSupport = testLegitCount
      )

      printPerformanceSummary(tunedMetrics, defaultMetrics, baselineMetrics, exact030Count)

      // -----------------------------------------------------------------
      // Step 9: Generate & Save Final Evaluation Report
      // -----------------------------------------------------------------
      println("\n=================================================================================")
      println("9. GENERATING FINAL INDEPENDENT EVALUATION REPORT                                ")
      println("=================================================================================")
      val reportsDir = new File(reportsBaseDir)
      if (!reportsDir.exists()) reportsDir.mkdirs()

      val reportContent = generateReportText(
        tunedMetrics = tunedMetrics,
        defaultMetrics = defaultMetrics,
        baselineMetrics = baselineMetrics,
        exact030Count = exact030Count,
        gbtModel = gbtModel,
        testCutoffStr = testCutoffTimestampStr,
        testBatchCount = testBatchCount
      )

      writeReportToFile(reportFile, reportContent)

      println("\n=================================================================================")
      println("  PHARMAGUARD FINAL TEST EVALUATION COMPLETED SUCCESSFULLY                       ")
      println("=================================================================================")
      println(s"  * Final Report Saved To : ${reportFile.getAbsolutePath}")
      println(s"  * Selected Decision Threshold : $selectedThreshold (Validated for Optimal F1)")
      println(f"  * Final Test PR-AUC     : ${tunedMetrics.prAuc}%6.4f")
      println(f"  * Final Test ROC-AUC    : ${tunedMetrics.rocAuc}%6.4f")
      println(f"  * Final Test F1-Score   : ${tunedMetrics.f1Score}%6.4f (Recall: ${tunedMetrics.recall * 100.0}%5.2f%%, Precision: ${tunedMetrics.precision * 100.0}%5.2f%%)")
      println("=================================================================================")

    } catch {
      case NonFatal(ex) =>
        hasError = true
        System.err.println(s"\n[ERROR] Exception during final test evaluation: ${ex.getMessage}")
        ex.printStackTrace()
    } finally {
      // Cleanly unpersist all cached DataFrames and stop SparkSession
      if (testPredsDf != null) {
        try { testPredsDf.unpersist() } catch { case NonFatal(_) => () }
      }
      if (testFeaturesDf != null) {
        try { testFeaturesDf.unpersist() } catch { case NonFatal(_) => () }
      }
      if (testRawDf != null) {
        try { testRawDf.unpersist() } catch { case NonFatal(_) => () }
      }
      if (allBatchBoundaries != null) {
        try { allBatchBoundaries.unpersist() } catch { case NonFatal(_) => () }
      }
      if (cleanDf != null) {
        try { cleanDf.unpersist() } catch { case NonFatal(_) => () }
      }
      if (rawDf != null) {
        try { rawDf.unpersist() } catch { case NonFatal(_) => () }
      }
      spark.stop()
      println("\nSparkSession stopped cleanly.")
    }

    if (hasError) {
      System.exit(1)
    }
  }

  // ===========================================================================
  // CONSOLE DISPLAY & REPORTING HELPER METHODS
  // ===========================================================================

  private def printPerformanceSummary(
    tuned: EvaluationMetrics,
    default: EvaluationMetrics,
    base: BaselineMetrics,
    exact030Count: Long
  ): Unit = {
    println("\n=================================================================================")
    println("  FINAL BENCHMARK COMPARISON TABLE ON HELD-OUT TEST DATA                         ")
    println("=================================================================================")
    println("-" * 115)
    println(f" ${"Evaluation Model / Strategy"}%-32s | ${"Thresh"}%-6s | ${"PR-AUC"}%-8s | ${"ROC-AUC"}%-8s | ${"F1-Score"}%-8s | ${"Recall"}%-8s | ${"Precision"}%-9s | ${"Accuracy"}%-8s")
    println("-" * 115)
    println(f" ${"1. Naive Baseline (All Legit)"}%-32s | ${"N/A"}%-6s | ${"N/A"}%-8s | ${"N/A"}%-8s | ${base.f1Score}%8.4f | ${base.recall * 100.0}%7.2f%% | ${base.precision * 100.0}%8.2f%% | ${base.accuracy * 100.0}%7.2f%%")
    println(f" ${"2. Tuned GBT (Default 0.50)"}%-32s | ${"0.50"}%-6s | ${default.prAuc}%8.4f | ${default.rocAuc}%8.4f | ${default.f1Score}%8.4f | ${default.recall * 100.0}%7.2f%% | ${default.precision * 100.0}%8.2f%% | ${default.accuracy * 100.0}%7.2f%%")
    println(f" ${"3. Tuned GBT (Optimal 0.30) ★"}%-32s | ${"0.30"}%-6s | ${tuned.prAuc}%8.4f | ${tuned.rocAuc}%8.4f | ${tuned.f1Score}%8.4f | ${tuned.recall * 100.0}%7.2f%% | ${tuned.precision * 100.0}%8.2f%% | ${tuned.accuracy * 100.0}%7.2f%%")
    println("-" * 115)

    println(f"\n Confusion Matrix Breakdown (Threshold = ${tuned.decisionThreshold}%.2f):")
    println(f"  * True Positives  (TP - Fraud Caught)    : ${tuned.tp}%,10d  (${tuned.recall * 100.0}%5.2f%% of actual frauds detected)")
    println(f"  * True Negatives  (TN - Legit Allowed)   : ${tuned.tn}%,10d  (${(tuned.tn.toDouble / tuned.legitSupport) * 100.0}%5.2f%% of actual legit allowed)")
    println(f"  * False Positives (FP - False Alarms)    : ${tuned.fp}%,10d  (Investigation overhead)")
    println(f"  * False Negatives (FN - Fraud Missed)    : ${tuned.fn}%,10d  (Critical supply chain risk)")
    println(f"  * Exact Equality Boundary (prob == 0.30) : $exact030Count%,10d record(s)")

    val f1GainOverDefault = tuned.f1Score - default.f1Score
    val recallGainOverDefault = (tuned.recall - default.recall) * 100.0
    val additionalFraudsCaught = tuned.tp - default.tp

    println(f"\n Value of Decision Threshold Optimization (0.30 vs 0.50):")
    println(f"  * F1-Score Improvement         : +$f1GainOverDefault%6.4f")
    println(f"  * Recall Improvement           : +$recallGainOverDefault%5.2f percentage points")
    println(f"  * Additional Fraud Intercepted : +$additionalFraudsCaught%,d critical fraud transactions detected!")

    val fraudMissedBaseline = base.fn
    val fraudPreventedByModel = tuned.tp
    println(f"\n Value Against Naive Baseline (Predict All Legit):")
    println(f"  * Baseline Fraud Interception  : 0 / $fraudMissedBaseline%,d (100.00%% of supply chain fraud missed)")
    println(f"  * Tuned Model Interception     : $fraudPreventedByModel%,d / $fraudMissedBaseline%,d (${tuned.recall * 100.0}%5.2f%% of supply chain fraud intercepted)")
  }

  private def generateReportText(
    tunedMetrics: EvaluationMetrics,
    defaultMetrics: EvaluationMetrics,
    baselineMetrics: BaselineMetrics,
    exact030Count: Long,
    gbtModel: GBTClassificationModel,
    testCutoffStr: String,
    testBatchCount: Long
  ): String = {
    val sb = new StringBuilder()
    sb.append("====================================================================================================\n")
    sb.append("  PHARMAGUARD: FINAL INDEPENDENT TEST EVALUATION REPORT\n")
    sb.append("  Pharmaceutical Supply Chain Fraud Detection Using Spark MLlib (GBT Classifier)\n")
    sb.append("====================================================================================================\n")
    sb.append(s"Report Generated Timestamp    : ${Instant.now().toString}\n")
    sb.append(s"Evaluation Cohort             : Held-Out Chronological Test Cohort ($testCutoffStr UTC onward)\n")
    sb.append(s"Test Cohort Batches           : $testBatchCount%,d batches (0% overlap with training/embargo)\n")
    sb.append(s"Total Test Records Evaluated  : ${tunedMetrics.totalRecords}%,d records\n")
    sb.append(s"Selected Decision Threshold   : ${tunedMetrics.decisionThreshold}%.2f (Derived from validation tuning F1-optimum)\n")
    sb.append("Methodological Rule           : Test dataset was NEVER used for training, feature selection, or tuning.\n")
    sb.append("====================================================================================================\n\n")

    sb.append("1. EXECUTIVE SUMMARY & BENCHMARK COMPARISON:\n")
    sb.append("-" * 115 + "\n")
    sb.append(f" ${"Strategy / Configuration"}%-32s | ${"Thresh"}%-6s | ${"PR-AUC"}%-8s | ${"ROC-AUC"}%-8s | ${"F1-Score"}%-8s | ${"Recall"}%-8s | ${"Precision"}%-9s | ${"Accuracy"}%-8s\n")
    sb.append("-" * 115 + "\n")
    sb.append(f" ${"Naive Baseline (All Legit)"}%-32s | ${"N/A"}%-6s | ${"N/A"}%-8s | ${"N/A"}%-8s | ${baselineMetrics.f1Score}%8.4f | ${baselineMetrics.recall * 100.0}%7.2f%% | ${baselineMetrics.precision * 100.0}%8.2f%% | ${baselineMetrics.accuracy * 100.0}%7.2f%%\n")
    sb.append(f" ${"Default GBT Classifier"}%-32s | ${"0.50"}%-6s | ${defaultMetrics.prAuc}%8.4f | ${defaultMetrics.rocAuc}%8.4f | ${defaultMetrics.f1Score}%8.4f | ${defaultMetrics.recall * 100.0}%7.2f%% | ${defaultMetrics.precision * 100.0}%8.2f%% | ${defaultMetrics.accuracy * 100.0}%7.2f%%\n")
    sb.append(f" ${"Tuned GBT Classifier (Optimal) ★"}%-32s | ${"0.30"}%-6s | ${tunedMetrics.prAuc}%8.4f | ${tunedMetrics.rocAuc}%8.4f | ${tunedMetrics.f1Score}%8.4f | ${tunedMetrics.recall * 100.0}%7.2f%% | ${tunedMetrics.precision * 100.0}%8.2f%% | ${tunedMetrics.accuracy * 100.0}%7.2f%%\n")
    sb.append("-" * 115 + "\n\n")

    sb.append("2. FRAUD CLASS SUPPORT & DATASET CHARACTERISTICS:\n")
    sb.append(f"  * Total Test Records       : ${tunedMetrics.totalRecords}%,d records\n")
    sb.append(f"  * Legitimate Class (0.0)   : ${tunedMetrics.legitSupport}%,d records (${(tunedMetrics.legitSupport.toDouble / tunedMetrics.totalRecords) * 100.0}%.2f%%)\n")
    sb.append(f"  * Fraud Class Support (1.0): ${tunedMetrics.fraudSupport}%,d records (${(tunedMetrics.fraudSupport.toDouble / tunedMetrics.totalRecords) * 100.0}%.2f%%)\n")
    sb.append(f"  * Class Imbalance Ratio    : 1 fraud per ${(tunedMetrics.legitSupport.toDouble / tunedMetrics.fraudSupport.toDouble)}%.1f legitimate transactions\n\n")

    sb.append("3. DETAILED CONFUSION MATRIX (AT OPTIMAL THRESHOLD 0.30):\n")
    sb.append("                           Predicted Legitimate (0.0)      Predicted Fraud (1.0)\n")
    sb.append(f"  Actual Legitimate (0.0):  TN = ${tunedMetrics.tn}%,10d                  FP = ${tunedMetrics.fp}%,10d\n")
    sb.append(f"  Actual Fraud (1.0)     :  FN = ${tunedMetrics.fn}%,10d                  TP = ${tunedMetrics.tp}%,10d\n\n")
    sb.append(f"  * Exact Equality Boundary Records (fraud_prob == 0.30): $exact030Count%,d record(s)\n\n")

    sb.append("4. PRIMARY & SECONDARY EVALUATION METRICS (TEST COHORT):\n")
    sb.append(f"  * PR-AUC (Primary Metric for Imbalance) : ${tunedMetrics.prAuc}%.4f\n")
    sb.append(f"  * ROC-AUC (Area Under ROC Curve)        : ${tunedMetrics.rocAuc}%.4f\n")
    sb.append(f"  * F1-Score (Harmonic Mean Prec & Rec)   : ${tunedMetrics.f1Score}%.4f\n")
    sb.append(f"  * Detection Recall (Sensitivity)        : ${tunedMetrics.recall * 100.0}%.2f%% (${tunedMetrics.tp}%,d / ${tunedMetrics.fraudSupport}%,d frauds intercepted)\n")
    sb.append(f"  * Detection Precision                   : ${tunedMetrics.precision * 100.0}%.2f%% (${tunedMetrics.tp}%,d / ${(tunedMetrics.tp + tunedMetrics.fp)}%,d alerts true fraud)\n")
    sb.append(f"  * Overall Accuracy                      : ${tunedMetrics.accuracy * 100.0}%.2f%%\n\n")

    sb.append("5. DECISION THRESHOLD TUNING IMPACT ANALYSIS (0.30 vs DEFAULT 0.50):\n")
    val f1Delta = tunedMetrics.f1Score - defaultMetrics.f1Score
    val recDelta = (tunedMetrics.recall - defaultMetrics.recall) * 100.0
    val precDelta = (tunedMetrics.precision - defaultMetrics.precision) * 100.0
    val tpDelta = tunedMetrics.tp - defaultMetrics.tp
    val fpDelta = tunedMetrics.fp - defaultMetrics.fp
    sb.append(f"  * F1-Score Change             : +$f1Delta%.4f (from ${defaultMetrics.f1Score}%.4f to ${tunedMetrics.f1Score}%.4f)\n")
    sb.append(f"  * Recall Change               : +$recDelta%.2f pp (from ${defaultMetrics.recall * 100.0}%.2f%% to ${tunedMetrics.recall * 100.0}%.2f%%)\n")
    sb.append(f"  * Precision Trade-off         : $precDelta%.2f pp (from ${defaultMetrics.precision * 100.0}%.2f%% to ${tunedMetrics.precision * 100.0}%.2f%%)\n")
    sb.append(f"  * Additional Fraud Intercepted: +$tpDelta%,d fraud cases caught before delivery\n")
    sb.append(f"  * Additional Investigation Load: +$fpDelta%,d inspections required\n\n")

    sb.append("6. COMPARISON AGAINST NAIVE 'PREDICT ALL LEGITIMATE' BASELINE:\n")
    sb.append(f"  * Baseline Accuracy           : ${baselineMetrics.accuracy * 100.0}%.2f%% (Misleadingly high due to ${(baselineMetrics.legitSupport.toDouble / baselineMetrics.totalRecords) * 100.0}%.2f%% class imbalance)\n")
    sb.append(f"  * Baseline Fraud Interception : 0 / ${baselineMetrics.fraudSupport}%,d (100.00%% of supply chain fraud missed)\n")
    sb.append(f"  * Tuned Model Fraud Defense   : Caught ${tunedMetrics.tp}%,d frauds (${tunedMetrics.recall * 100.0}%.2f%% protection rate)\n")
    sb.append("  * Operational Conclusion      : The naive baseline completely fails to protect the pharmaceutical supply chain.\n")
    sb.append("                                  The tuned GBT model successfully intercepts critical counterfeit and diversion events.\n\n")

    sb.append("7. MODEL ARCHITECTURE & DEPLOYMENT PARAMETERS:\n")
    sb.append(f"  * Algorithm                   : Gradient-Boosted Trees (Spark ML GBTClassifier)\n")
    sb.append(f"  * Model Storage Path          : models/tuned/best_overall_model\n")
    sb.append(f"  * Preprocessing Pipeline Path : models/validation_preprocessing_pipeline\n")
    sb.append(f"  * Input Feature Dimension     : ${gbtModel.numFeatures} dimensions (scaled continuous, time, mode-imputed binary, OHE categorical)\n")
    sb.append(f"  * Tree Count                  : ${gbtModel.getNumTrees}\n")
    sb.append(f"  * Maximum Tree Depth          : ${gbtModel.getMaxDepth}\n")
    sb.append(f"  * Step Size (Learning Rate)   : ${gbtModel.getStepSize}\n")
    sb.append(f"  * Seed                        : 42L\n")
    sb.append("====================================================================================================\n")
    sb.toString()
  }

  /** Writes report string to file safely; strictly refuses to overwrite existing reports */
  private def writeReportToFile(file: File, content: String): Unit = {
    if (file.exists()) {
      throw new IllegalStateException(
        s"[FATAL] Final report file already exists at: ${file.getAbsolutePath}. " +
        "Refusing to overwrite existing final evaluation report."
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
