package com.pharmaguard

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler}
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.storage.StorageLevel
import java.io.File
import java.nio.file.Files
import java.time.{Instant, LocalDateTime, ZoneOffset}
import java.time.format.DateTimeFormatter
import java.util.UUID
import scala.collection.mutable.ListBuffer
import scala.util.control.NonFatal

/**
 * ValidationDataPreparation
 *
 * Phase 4: Zero-Leakage Validation Partition Preparation for PharmaGuard.
 *
 * Requirements & Methodological Safeguards:
 * 1. Reads the original data/raw/transactions.csv.
 * 2. Robust timestamp inspection and parsing (handling StringType with fallback formats and TimestampType in UTC).
 * 3. Restricts candidate cohort to batches belonging strictly to original training period:
 *    batch_max_time < T_test_cutoff (2025-11-20T00:00:00 UTC).
 * 4. Derives validation cutoff T_val_cutoff using 80th-percentile timestamp of eligible training records.
 * 5. Partitions eligible training batches into:
 *    - train_tuning : batch_max_time < T_val_cutoff
 *    - val          : batch_min_time >= T_val_cutoff
 *    - embargo      : batch_min_time < T_val_cutoff AND batch_max_time >= T_val_cutoff (purged)
 * 6. Complete partition accounting assertions:
 *    - train_tuning + val + embargo accounts for every eligible batch and record.
 *    - Reports batches excluded due to crossing or starting after original test cutoff.
 * 7. Zero Preprocessing Leakage:
 *    - Fits a NEW Spark ML Pipeline exclusively on train_tuning_raw.
 *    - Validation data is transformed using this pipeline without influencing any parameters.
 * 8. Verification Assertions:
 *    - Zero batch_id overlap between train_tuning and val.
 *    - Zero batch_id overlap between val and the original test dataset.
 *    - Validation period strictly concludes before original test period begins.
 *    - Zero nulls, binary labels {0.0, 1.0}, and consistent feature vectors.
 *    - Explicit class-presence check verifying both classes (0.0 and 1.0) exist in both partitions.
 * 9. Two-Phase Safe Staging & Atomic Output Writing:
 *    - UUID-based staging directories written first.
 *    - If staging path already exists, execution aborts to protect state.
 *    - Staging output verification before committing.
 *    - Atomic commit via java.nio.file.Files.move without REPLACE_EXISTING.
 *    - Safe rollback of newly committed outputs on failure.
 *    - Guaranteed unpersistence of all cached DataFrames and SparkSession closure in finally.
 */
object ValidationDataPreparation {

  /**
   * Recursively deletes a file or directory.
   */
  private def deleteRecursively(file: File): Boolean = {
    if (file == null || !file.exists()) return true
    if (file.isDirectory) {
      val entries = file.listFiles()
      if (entries != null) {
        entries.foreach(deleteRecursively)
      }
    }
    file.delete()
  }

  def main(args: Array[String]): Unit = {
    println("=================================================================================")
    println("  PharmaGuard – Zero-Leakage Validation Data Preparation (Spark ML)              ")
    println("=================================================================================")

    val rawDataPath = "data/raw/transactions.csv"
    val existingTestPath = "data/processed/test"
    val existingTrainPath = "data/processed/train"
    val trainTuningOutputDir = "data/processed/train_tuning"
    val valOutputDir = "data/processed/val"
    val pipelineModelOutputDir = "models/validation_preprocessing_pipeline"

    val testCutoffTimestampStr = "2025-11-20T00:00:00"
    val timestampFormatT = "yyyy-MM-dd'T'HH:mm:ss"
    val timestampFormatSpace = "yyyy-MM-dd HH:mm:ss"
    val timestampFormat = timestampFormatT

    // Verify source datasets exist before initializing Spark
    val rawFile = new File(rawDataPath)
    val testDir = new File(existingTestPath)
    val trainDir = new File(existingTrainPath)

    if (!rawFile.exists()) {
      System.err.println(s"[ERROR] Raw dataset not found at: ${rawFile.getAbsolutePath}")
      System.exit(1)
    }
    if (!testDir.exists() || !trainDir.exists()) {
      System.err.println(s"[ERROR] Existing processed train/test datasets not found.")
      System.err.println(s" Train exists (${trainDir.exists()}): ${trainDir.getAbsolutePath}")
      System.err.println(s" Test exists  (${testDir.exists()}): ${testDir.getAbsolutePath}")
      System.exit(1)
    }

    // Pre-flight check: Verify NONE of the target output paths already exist
    val targetTrainTuning = new File(trainTuningOutputDir)
    val targetVal = new File(valOutputDir)
    val targetPipeline = new File(pipelineModelOutputDir)

    val existingTargets = Seq(
      ("train_tuning output directory", targetTrainTuning),
      ("val output directory", targetVal),
      ("validation preprocessing pipeline directory", targetPipeline)
    ).filter(_._2.exists())

    if (existingTargets.nonEmpty) {
      System.err.println("[ERROR] One or more target output destinations already exist:")
      existingTargets.foreach { case (name, file) =>
        System.err.println(s"  - $name: ${file.getAbsolutePath}")
      }
      System.err.println("[ERROR] Halting execution to prevent unintentional overwrite or corruption.")
      System.err.println("[ERROR] Please remove existing outputs before running.")
      System.exit(1)
    }

    // Initialize local SparkSession matching project architecture
    val spark: SparkSession = SparkSession.builder()
      .appName("PharmaGuard-ValidationDataPreparation")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    // Declare all persisted DataFrames outside try to guarantee complete cleanup in finally
    var rawDf: DataFrame = null
    var cleanDf: DataFrame = null
    var allBatchBoundaries: DataFrame = null
    var eligibleTrainBatches: DataFrame = null
    var eligibleTrainDf: DataFrame = null
    var trainTuningBatchKeys: DataFrame = null
    var valBatchKeys: DataFrame = null
    var embargoBatchKeys: DataFrame = null
    var trainTuningRaw: DataFrame = null
    var valRaw: DataFrame = null
    var embargoRaw: DataFrame = null
    var finalTrainTuningDf: DataFrame = null
    var finalValDf: DataFrame = null

    // Track staging and committed directories
    var trainTuningStaging: File = null
    var valStaging: File = null
    var pipelineModelStaging: File = null
    val committedDestinations = ListBuffer[File]()
    var hasError: Boolean = false

    try {
      println(s"\n>>> Loading raw transactions from: $rawDataPath ...")
      rawDf = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "PERMISSIVE")
        .csv(rawDataPath)

      rawDf.persist(StorageLevel.MEMORY_AND_DISK)
      val totalRawRecords = rawDf.count()
      println(f"Loaded total raw transactions: $totalRawRecords%,d")

      // -----------------------------------------------------------------
      // Step 1: Inspect Raw Schema and Timestamp Types
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("1. RAW SCHEMA & TIMESTAMP INSPECTION                            ")
      println("-----------------------------------------------------------------")
      val rawTsType = rawDf.schema("timestamp").dataType
      println(s"Raw 'timestamp' column datatype: $rawTsType")
      println("Sample Raw Timestamp Values:")
      rawDf.select("timestamp").show(5, truncate = false)

      // -----------------------------------------------------------------
      // Step 2: Target Label Validation & Extraction
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("2. TARGET LABEL VALIDATION (is_fraud_ground_truth)               ")
      println("-----------------------------------------------------------------")
      val missingTargetCount = rawDf.filter(col("is_fraud_ground_truth").isNull).count()
      println(f" - Records with missing target labels: $missingTargetCount%,d (excluded)")

      val validTargetDf = rawDf.filter(col("is_fraud_ground_truth").isNotNull)
        .withColumn(
          "label",
          when(col("is_fraud_ground_truth") === true, 1.0)
            .when(col("is_fraud_ground_truth") === false, 0.0)
        )

      // -----------------------------------------------------------------
      // Step 3: Explicit Timestamp Parsing in UTC & Derived Temporal Features
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("3. TIMESTAMP PARSING (UTC) & TIME FEATURE EXTRACTION            ")
      println("-----------------------------------------------------------------")
      println(s"Source timestamp column data type: $rawTsType")

      val withTimeDf = rawTsType match {
        case TimestampType =>
          println(" -> Column is already TimestampType. Using timestamp directly.")
          validTargetDf.withColumn("parsed_ts", col("timestamp"))
        case StringType =>
          println(s" -> Column is StringType. Parsing with fallback formats ['$timestampFormatT', '$timestampFormatSpace'] in UTC.")
          validTargetDf.withColumn(
            "parsed_ts",
            coalesce(
              to_timestamp(col("timestamp"), timestampFormatT),
              to_timestamp(col("timestamp"), timestampFormatSpace)
            )
          )
        case other =>
          println(s" -> Column is $other. Casting to StringType and parsing with fallback formats ['$timestampFormatT', '$timestampFormatSpace'] in UTC.")
          validTargetDf.withColumn(
            "parsed_ts",
            coalesce(
              to_timestamp(col("timestamp").cast(StringType), timestampFormatT),
              to_timestamp(col("timestamp").cast(StringType), timestampFormatSpace)
            )
          )
      }

      // Assert parsed_ts is valid Spark TimestampType
      val parsedTsType = withTimeDf.schema("parsed_ts").dataType
      if (parsedTsType != TimestampType) {
        throw new IllegalStateException(s"[FATAL] parsed_ts has unexpected data type: $parsedTsType (expected TimestampType)")
      }

      val invalidTimestampCount = withTimeDf.filter(col("parsed_ts").isNull).count()
      println(f" - Records with unparseable or null timestamps: $invalidTimestampCount%,d (excluded)")

      val validDataDf = withTimeDf.filter(col("parsed_ts").isNotNull)
        .withColumn("hour_of_day", hour(col("parsed_ts")).cast(DoubleType))
        .withColumn("day_of_week", dayofweek(col("parsed_ts")).cast(DoubleType))
        .withColumn("is_weekend", when(col("day_of_week").isin(1.0, 7.0), 1.0).otherwise(0.0))

      // -----------------------------------------------------------------
      // Step 4: Approved 23-Feature Preparation & Type Standardization
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("4. FEATURE PREPARATION & TYPE STANDARDIZATION                   ")
      println("-----------------------------------------------------------------")
      val binaryCols = Array(
        "is_cross_border",
        "customs_event",
        "qr_verified",
        "rfid_scanned",
        "seal_intact",
        "door_open"
      )

      cleanDf = validDataDf
      // Preserve binary missingness as null (do not coerce null to 0.0)
      for (bCol <- binaryCols) {
        cleanDf = cleanDf.withColumn(
          s"${bCol}_bin",
          when(col(bCol) === true, 1.0)
            .when(col(bCol) === false, 0.0)
            .otherwise(lit(null).cast(DoubleType))
        )
      }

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

      val catCols = Array("country", "event_type", "actor_type", "actor_country")
      for (cCol <- catCols) {
        cleanDf = cleanDf.withColumn(
          s"${cCol}_clean",
          when(col(cCol).isNull || trim(col(cCol)) === "", "UNKNOWN").otherwise(trim(col(cCol)))
        )
      }

      // Filter out records with null or blank batch_id
      val missingBatchIdCount = cleanDf.filter(col("batch_id").isNull || trim(col("batch_id")) === "").count()
      println(f" - Records with missing/blank batch_id: $missingBatchIdCount%,d (excluded)")
      cleanDf = cleanDf.filter(col("batch_id").isNotNull && trim(col("batch_id")) =!= "")

      cleanDf.persist(StorageLevel.MEMORY_AND_DISK)
      val totalCleanRecords = cleanDf.count()
      println(f"Total clean eligible records across all batches: $totalCleanRecords%,d")

      // -----------------------------------------------------------------
      // Step 5: Cohort Isolation & Complete Partition Accounting
      // -----------------------------------------------------------------
      println("\n=================================================================")
      println("5. ORIGINAL TRAINING COHORT ISOLATION & PARTITION ACCOUNTING     ")
      println("=================================================================")
      val testCutoffTs = to_timestamp(lit(testCutoffTimestampStr), timestampFormat)
      println(s"Original Test Cutoff (T_test_cutoff): $testCutoffTimestampStr (UTC)")

      // Compute boundaries for all batches in the dataset
      allBatchBoundaries = cleanDf
        .groupBy("batch_id")
        .agg(
          min("parsed_ts").alias("batch_min_time"),
          max("parsed_ts").alias("batch_max_time"),
          count("*").alias("batch_record_count")
        )
        .persist(StorageLevel.MEMORY_AND_DISK)

      val totalUniqueBatches = allBatchBoundaries.count()
      println(f"Total Unique Batches in Dataset: $totalUniqueBatches%,d")

      // Isolate eligible training batches: batch_max_time < T_test_cutoff
      eligibleTrainBatches = allBatchBoundaries
        .filter(col("batch_max_time") < testCutoffTs)
        .persist(StorageLevel.MEMORY_AND_DISK)

      val eligibleTrainBatchCount = eligibleTrainBatches.count()

      // Report batches excluded because they cross or start after original test cutoff
      val excludedBatchesDf = allBatchBoundaries.filter(col("batch_max_time") >= testCutoffTs)
      val excludedBatchCount = excludedBatchesDf.count()

      val excludedStraddlingBatches = allBatchBoundaries.filter(
        col("batch_min_time") < testCutoffTs && col("batch_max_time") >= testCutoffTs
      )
      val excludedFutureBatches = allBatchBoundaries.filter(col("batch_min_time") >= testCutoffTs)

      println(f"\n --- Original Test Boundary Accounting ---")
      println(f"  * Eligible Training Batches (max_time < T_test_cutoff) : $eligibleTrainBatchCount%,d batches")
      println(f"  * Excluded Batches Crossing / After T_test_cutoff     : $excludedBatchCount%,d batches")
      println(f"    - Original Embargo Batches (cross test cutoff)       : ${excludedStraddlingBatches.count()}%,d batches")
      println(f"    - Original Test Batches (all events >= test cutoff)  : ${excludedFutureBatches.count()}%,d batches")
      println(f"  * Sum Check: ${(eligibleTrainBatchCount + excludedBatchCount)}%,d / $totalUniqueBatches%,d batches accounted for.")

      // Isolate eligible training records
      eligibleTrainDf = cleanDf.join(eligibleTrainBatches.select("batch_id"), Seq("batch_id"), "inner")
        .persist(StorageLevel.MEMORY_AND_DISK)
      val eligibleTrainRecordCount = eligibleTrainDf.count()

      println(f"\nTotal Eligible Training Records Entering Validation Split: $eligibleTrainRecordCount%,d records")

      // -----------------------------------------------------------------
      // Step 6: Derive Validation Cutoff (T_val_cutoff) via approxQuantile
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("6. VALIDATION CUTOFF DETERMINATION (approxQuantile 0.80)         ")
      println("-----------------------------------------------------------------")
      val valQuantiles = eligibleTrainDf
        .withColumn("ts_epoch_sec", unix_timestamp(col("parsed_ts")).cast(DoubleType))
        .stat
        .approxQuantile("ts_epoch_sec", Array(0.80), 0.001)

      val valCutoffEpochSec = valQuantiles.head.toLong
      val tsFormatter = DateTimeFormatter.ofPattern(timestampFormat)
      val valCutoffTimestampStr = LocalDateTime.ofInstant(Instant.ofEpochSecond(valCutoffEpochSec), ZoneOffset.UTC)
        .format(tsFormatter)
      val valCutoffTs = to_timestamp(lit(valCutoffTimestampStr), timestampFormat)

      println(f"Derived Validation Cutoff Timestamp (T_val_cutoff): $valCutoffTimestampStr (UTC)")

      // -----------------------------------------------------------------
      // Step 7: Classify Eligible Batches into Exactly One Group
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("7. BATCH CLASSIFICATION & EMBARGO LOGIC                         ")
      println("-----------------------------------------------------------------")
      // 1. train_tuning: batch_max_time < T_val_cutoff
      trainTuningBatchKeys = eligibleTrainBatches
        .filter(col("batch_max_time") < valCutoffTs)
        .select("batch_id")
        .persist(StorageLevel.MEMORY_AND_DISK)

      // 2. val: batch_min_time >= T_val_cutoff
      valBatchKeys = eligibleTrainBatches
        .filter(col("batch_min_time") >= valCutoffTs)
        .select("batch_id")
        .persist(StorageLevel.MEMORY_AND_DISK)

      // 3. embargo: batch_min_time < T_val_cutoff AND batch_max_time >= T_val_cutoff
      embargoBatchKeys = eligibleTrainBatches
        .filter(col("batch_min_time") < valCutoffTs && col("batch_max_time") >= valCutoffTs)
        .select("batch_id")
        .persist(StorageLevel.MEMORY_AND_DISK)

      val trainTuningBatchCount = trainTuningBatchKeys.count()
      val valBatchCount = valBatchKeys.count()
      val embargoBatchCount = embargoBatchKeys.count()

      // Materialize partitions
      trainTuningRaw = eligibleTrainDf.join(trainTuningBatchKeys, Seq("batch_id"), "inner")
        .persist(StorageLevel.MEMORY_AND_DISK)
      valRaw = eligibleTrainDf.join(valBatchKeys, Seq("batch_id"), "inner")
        .persist(StorageLevel.MEMORY_AND_DISK)
      embargoRaw = eligibleTrainDf.join(embargoBatchKeys, Seq("batch_id"), "inner")
        .persist(StorageLevel.MEMORY_AND_DISK)

      val trainTuningCount = trainTuningRaw.count()
      val valCount = valRaw.count()
      val embargoCount = embargoRaw.count()

      val trainTuningFraud = trainTuningRaw.filter(col("label") === 1.0).count()
      val valFraud = valRaw.filter(col("label") === 1.0).count()
      val embargoFraud = embargoRaw.filter(col("label") === 1.0).count()

      println(f" --- Validation Partition Breakdown ---")
      println(f"  * Train-Tuning (all events < T_val_cutoff)     : $trainTuningCount%,10d records | $trainTuningBatchCount%,6d batches | Fraud: $trainTuningFraud%,6d (${(trainTuningFraud.toDouble / trainTuningCount) * 100.0}%5.2f%%)")
      println(f"  * Validation   (all events >= T_val_cutoff)    : $valCount%,10d records | $valBatchCount%,6d batches | Fraud: $valFraud%,6d (${(valFraud.toDouble / valCount) * 100.0}%5.2f%%)")
      println(f"  * Embargo Buffer (crosses T_val_cutoff - PURGED): $embargoCount%,10d records | $embargoBatchCount%,6d batches | Fraud: $embargoFraud%,6d (${(embargoFraud.toDouble / embargoCount) * 100.0}%5.2f%%)")

      // Complete partition accounting assertion
      val totalBatchesAccounted = trainTuningBatchCount + valBatchCount + embargoBatchCount
      val totalRecordsAccounted = trainTuningCount + valCount + embargoCount

      println(f"\n --- Complete Partition Accounting Verification ---")
      println(f"  * Batch Accounting  : $totalBatchesAccounted%,d / $eligibleTrainBatchCount%,d eligible batches accounted for.")
      println(f"  * Record Accounting : $totalRecordsAccounted%,d / $eligibleTrainRecordCount%,d eligible records accounted for.")

      if (totalBatchesAccounted != eligibleTrainBatchCount) {
        throw new IllegalStateException(s"[ERROR] Batch accounting mismatch! Expected $eligibleTrainBatchCount, got $totalBatchesAccounted")
      }
      if (totalRecordsAccounted != eligibleTrainRecordCount) {
        throw new IllegalStateException(s"[ERROR] Record accounting mismatch! Expected $eligibleTrainRecordCount, got $totalRecordsAccounted")
      }
      println(" [PASS] Complete partition accounting verified.")

      // -----------------------------------------------------------------
      // Step 8: Zero-Leakage Pipeline Construction & Training-Only Fitting
      // -----------------------------------------------------------------
      println("\n=================================================================")
      println("8. ZERO-LEAKAGE PIPELINE FITTING (TRAIN_TUNING ONLY)             ")
      println("=================================================================")
      println(">>> Constructing transformation pipeline stages...")

      // 1. Continuous Numerical Imputation (median strategy fitted on train_tuning only)
      val numColsImputed = numColsToImpute.map(_ + "_imp")
      val numImputer = new Imputer()
        .setInputCols(numColsToImpute)
        .setOutputCols(numColsImputed)
        .setStrategy("median")

      // 2. Binary Feature Imputation (mode strategy fitted on train_tuning only)
      val binaryInputCols = binaryCols.map(_ + "_bin")
      val binaryImputedCols = binaryCols.map(_ + "_imp")
      val binaryImputer = new Imputer()
        .setInputCols(binaryInputCols)
        .setOutputCols(binaryImputedCols)
        .setStrategy("mode")

      // 3. Numerical Vector Assembler & StandardScaler (mean=true, std=true)
      val numColsForScaling = numColsImputed ++ Array("hour_of_day", "day_of_week")
      val numAssembler = new VectorAssembler()
        .setInputCols(numColsForScaling)
        .setOutputCol("num_raw_vec")
        .setHandleInvalid("keep")

      val scaler = new StandardScaler()
        .setInputCol("num_raw_vec")
        .setOutputCol("num_scaled_vec")
        .setWithMean(true)
        .setWithStd(true)

      // 4. Categorical StringIndexer & OneHotEncoder (handleInvalid = "keep")
      val catCleanCols = catCols.map(_ + "_clean")
      val catIndexedCols = catCols.map(_ + "_idx")
      val catEncodedCols = catCols.map(_ + "_ohe")

      val stringIndexer = new StringIndexer()
        .setInputCols(catCleanCols)
        .setOutputCols(catIndexedCols)
        .setHandleInvalid("keep")

      val oneHotEncoder = new OneHotEncoder()
        .setInputCols(catIndexedCols)
        .setOutputCols(catEncodedCols)
        .setHandleInvalid("keep")

      // 5. Final Feature Vector Assembler
      // Combines: scaled continuous & time (12) + mode-imputed binaries (6) + is_weekend (1) + one-hot categoricals
      val finalAssemblerInputs = Array("num_scaled_vec") ++
        binaryImputedCols ++
        Array("is_weekend") ++
        catEncodedCols

      val finalAssembler = new VectorAssembler()
        .setInputCols(finalAssemblerInputs)
        .setOutputCol("features")
        .setHandleInvalid("keep")

      val pipeline = new Pipeline().setStages(Array(
        numImputer,
        binaryImputer,
        numAssembler,
        scaler,
        stringIndexer,
        oneHotEncoder,
        finalAssembler
      ))

      println(">>> Fitting pipeline EXCLUSIVELY on train_tuning_raw...")
      val valPipelineModel = pipeline.fit(trainTuningRaw)
      println(">>> Validation pipeline fitted successfully (deferred saving until after verification).")

      // -----------------------------------------------------------------
      // Step 9: Transform Datasets Using Fitted Validation Pipeline
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("9. TRANSFORMING DATASETS WITH FITTED PIPELINE                   ")
      println("-----------------------------------------------------------------")
      val processedTrainTuningFull = valPipelineModel.transform(trainTuningRaw)
      val processedValFull = valPipelineModel.transform(valRaw)

      finalTrainTuningDf = processedTrainTuningFull
        .select(col("batch_id"), col("parsed_ts").alias("timestamp"), col("label"), col("features"))
        .persist(StorageLevel.MEMORY_AND_DISK)

      finalValDf = processedValFull
        .select(col("batch_id"), col("parsed_ts").alias("timestamp"), col("label"), col("features"))
        .persist(StorageLevel.MEMORY_AND_DISK)

      // -----------------------------------------------------------------
      // Step 10: Validation Assertions & Cross-Partition Integrity Audits
      // -----------------------------------------------------------------
      println("\n=================================================================")
      println("10. INTEGRITY AUDITS & CROSS-PARTITION ASSERTIONS                ")
      println("=================================================================")

      // Check A: Zero batch overlap between train_tuning and val
      val trainValOverlap = finalTrainTuningDf.select("batch_id").intersect(finalValDf.select("batch_id")).count()
      println(f" Overlap (train_tuning vs. val) : $trainValOverlap%,d batches")
      if (trainValOverlap > 0) {
        throw new IllegalStateException(s"[FATAL] Detected $trainValOverlap overlapping batches between train_tuning and val!")
      }
      println(" [PASS] Zero batch overlap between train_tuning and val.")

      // Check B: Zero batch overlap between val and the original test dataset
      println(s"\n>>> Inspecting original test dataset from: $existingTestPath ...")
      val existingTestDf = spark.read.parquet(existingTestPath)
      println(s"Original Test Dataset 'timestamp' datatype: ${existingTestDf.schema("timestamp").dataType}")

      val valTestOverlap = finalValDf.select("batch_id").intersect(existingTestDf.select("batch_id")).count()
      val trainTestOverlap = finalTrainTuningDf.select("batch_id").intersect(existingTestDf.select("batch_id")).count()
      println(f" Overlap (val vs. original test)          : $valTestOverlap%,d batches")
      println(f" Overlap (train_tuning vs. original test) : $trainTestOverlap%,d batches")

      if (valTestOverlap > 0 || trainTestOverlap > 0) {
        throw new IllegalStateException(s"[FATAL] Batch leakage into original test set detected!")
      }
      println(" [PASS] Zero batch overlap between validation partitions and original test dataset.")

      // Check C: Temporal hierarchy verification
      val maxTrainTuningEpoch = trainTuningRaw.select(max(unix_timestamp(col("parsed_ts")))).head().getAs[Long](0)
      val minValEpoch = valRaw.select(min(unix_timestamp(col("parsed_ts")))).head().getAs[Long](0)
      val maxValEpoch = valRaw.select(max(unix_timestamp(col("parsed_ts")))).head().getAs[Long](0)

      val testTsCol = existingTestDf.schema("timestamp").dataType match {
        case TimestampType => col("timestamp")
        case StringType    =>
          coalesce(
            to_timestamp(col("timestamp"), timestampFormatT),
            to_timestamp(col("timestamp"), timestampFormatSpace)
          )
        case _             =>
          coalesce(
            to_timestamp(col("timestamp").cast(StringType), timestampFormatT),
            to_timestamp(col("timestamp").cast(StringType), timestampFormatSpace)
          )
      }
      val minTestEpoch = existingTestDf.select(min(unix_timestamp(testTsCol))).head().getAs[Long](0)

      val maxTrainTuningStr = LocalDateTime.ofInstant(Instant.ofEpochSecond(maxTrainTuningEpoch), ZoneOffset.UTC).format(tsFormatter)
      val minValStr = LocalDateTime.ofInstant(Instant.ofEpochSecond(minValEpoch), ZoneOffset.UTC).format(tsFormatter)
      val maxValStr = LocalDateTime.ofInstant(Instant.ofEpochSecond(maxValEpoch), ZoneOffset.UTC).format(tsFormatter)
      val minTestStr = LocalDateTime.ofInstant(Instant.ofEpochSecond(minTestEpoch), ZoneOffset.UTC).format(tsFormatter)

      println(f"\n --- Temporal Hierarchy Verification ---")
      println(s"  * Max train_tuning timestamp : $maxTrainTuningStr (must be < T_val_cutoff: $valCutoffTimestampStr)")
      println(s"  * Min validation timestamp   : $minValStr (must be >= T_val_cutoff: $valCutoffTimestampStr)")
      println(s"  * Max validation timestamp   : $maxValStr (must be < T_test_cutoff: $testCutoffTimestampStr)")
      println(s"  * Min test timestamp         : $minTestStr (must be >= T_test_cutoff: $testCutoffTimestampStr)")

      if (maxTrainTuningEpoch >= valCutoffEpochSec || minValEpoch < valCutoffEpochSec) {
        throw new IllegalStateException("[FATAL] Temporal order violation between train_tuning and val!")
      }
      val testCutoffEpochSec = LocalDateTime.parse(testCutoffTimestampStr, tsFormatter).toEpochSecond(ZoneOffset.UTC)
      if (maxValEpoch >= testCutoffEpochSec || minTestEpoch < testCutoffEpochSec) {
        throw new IllegalStateException("[FATAL] Temporal order violation between val and original test partition!")
      }
      println(" [PASS] Strict chronological order confirmed: train_tuning < T_val_cutoff <= val < T_test_cutoff <= test.")

      // Check D: Null value checks
      val expectedCols = Seq("batch_id", "timestamp", "label", "features")
      val trainTuningNulls = finalTrainTuningDf.select(expectedCols.map(c => count(when(col(c).isNull, 1)).alias(c)): _*).head()
      val valNulls = finalValDf.select(expectedCols.map(c => count(when(col(c).isNull, 1)).alias(c)): _*).head()

      var totalNulls = 0L
      for (c <- expectedCols) {
        totalNulls += trainTuningNulls.getAs[Long](c)
        totalNulls += valNulls.getAs[Long](c)
      }
      if (totalNulls > 0L) {
        throw new IllegalStateException(s"[FATAL] Detected $totalNulls null values in final output columns!")
      }
      println(" [PASS] Zero null values in batch_id, timestamp, label, and features.")

      // Check E: Feature vector dimension verification (derived dynamically from fitted pipeline)
      val trainSampleVec = finalTrainTuningDf.select("features").head().getAs[Vector]("features")
      val valSampleVec = finalValDf.select("features").head().getAs[Vector]("features")
      val trainDim = trainSampleVec.size
      val valDim = valSampleVec.size

      println(s" Feature Vector Dimension Check:")
      println(s"  * Derived train_tuning feature dimension : $trainDim")
      println(s"  * Derived validation feature dimension   : $valDim")

      if (trainDim != valDim) {
        throw new IllegalStateException(s"[FATAL] Feature dimension mismatch between partitions: train_tuning=$trainDim, val=$valDim")
      }
      val actualDim = trainDim

      val vectorSizeUdf = udf((v: Vector) => if (v != null) v.size else -1)
      val nonConformingTrain = finalTrainTuningDf.filter(vectorSizeUdf(col("features")) =!= actualDim).count()
      val nonConformingVal = finalValDf.filter(vectorSizeUdf(col("features")) =!= actualDim).count()

      if (nonConformingTrain > 0L || nonConformingVal > 0L) {
        throw new IllegalStateException(s"[FATAL] Non-conforming feature vectors found! train_tuning non-conforming: $nonConformingTrain, val non-conforming: $nonConformingVal (Expected dimension: $actualDim)")
      }
      println(f" [PASS] Consistent $actualDim-dimensional feature vectors across all training and validation records.")

      // Check F: Binary target label domain and class-presence verification
      val invalidTrainLabels = finalTrainTuningDf.filter(!col("label").isin(0.0, 1.0)).count()
      val invalidValLabels = finalValDf.filter(!col("label").isin(0.0, 1.0)).count()
      if (invalidTrainLabels > 0L || invalidValLabels > 0L) {
        throw new IllegalStateException("[FATAL] Non-binary label values detected in final output datasets!")
      }

      val trainTotal = finalTrainTuningDf.count()
      val trainLegitCount = finalTrainTuningDf.filter(col("label") === 0.0).count()
      val trainFraudCount = finalTrainTuningDf.filter(col("label") === 1.0).count()
      val trainLegitPct = if (trainTotal > 0) (trainLegitCount.toDouble / trainTotal) * 100.0 else 0.0
      val trainFraudPct = if (trainTotal > 0) (trainFraudCount.toDouble / trainTotal) * 100.0 else 0.0

      val valTotal = finalValDf.count()
      val valLegitCount = finalValDf.filter(col("label") === 0.0).count()
      val valFraudCount = finalValDf.filter(col("label") === 1.0).count()
      val valLegitPct = if (valTotal > 0) (valLegitCount.toDouble / valTotal) * 100.0 else 0.0
      val valFraudPct = if (valTotal > 0) (valFraudCount.toDouble / valTotal) * 100.0 else 0.0

      println(f"\n --- Class-Presence & Distribution Verification ---")
      println(f"  * Train-Tuning Total Records : $trainTotal%,d")
      println(f"    - Legitimate (0.0)         : $trainLegitCount%,10d ($trainLegitPct%6.2f%%)")
      println(f"    - Fraudulent (1.0)         : $trainFraudCount%,10d ($trainFraudPct%6.2f%%)")
      println(f"  * Validation Total Records   : $valTotal%,d")
      println(f"    - Legitimate (0.0)         : $valLegitCount%,10d ($valLegitPct%6.2f%%)")
      println(f"    - Fraudulent (1.0)         : $valFraudCount%,10d ($valFraudPct%6.2f%%)")

      if (trainLegitCount == 0L || trainFraudCount == 0L) {
        throw new IllegalStateException(s"[FATAL] Missing class in train_tuning! Legit: $trainLegitCount, Fraud: $trainFraudCount. Both classes must be present.")
      }
      if (valLegitCount == 0L || valFraudCount == 0L) {
        throw new IllegalStateException(s"[FATAL] Missing class in val! Legit: $valLegitCount, Fraud: $valFraudCount. Both classes must be present.")
      }
      println(" [PASS] Both classes (0.0 and 1.0) are present in both train_tuning and validation datasets.")

      // -----------------------------------------------------------------
      // Step 11: Staging Writes & Staging Output Verification
      // -----------------------------------------------------------------
      println("\n=================================================================")
      println("11. STAGING WRITES & ARTIFACT VERIFICATION                      ")
      println("=================================================================")
      val stagingUuid = UUID.randomUUID().toString
      trainTuningStaging = new File(s"${trainTuningOutputDir}_staging_$stagingUuid")
      valStaging = new File(s"${valOutputDir}_staging_$stagingUuid")
      pipelineModelStaging = new File(s"${pipelineModelOutputDir}_staging_$stagingUuid")

      // Abort if generated staging directory already exists
      val existingStagingPaths = Seq(
        ("train_tuning staging directory", trainTuningStaging),
        ("val staging directory", valStaging),
        ("pipeline model staging directory", pipelineModelStaging)
      ).filter(_._2.exists())

      if (existingStagingPaths.nonEmpty) {
        val paths = existingStagingPaths.map(p => s"${p._1}: ${p._2.getAbsolutePath}").mkString(", ")
        throw new IllegalStateException(s"[FATAL] Staging collision! Staging directory already exists: $paths. Aborting to protect state.")
      }

      println(s">>> Writing train_tuning Parquet to staging: ${trainTuningStaging.getPath} ...")
      finalTrainTuningDf.write.parquet(trainTuningStaging.getPath)

      println(s">>> Writing val Parquet to staging: ${valStaging.getPath} ...")
      finalValDf.write.parquet(valStaging.getPath)

      println(s">>> Saving validation PipelineModel to staging: ${pipelineModelStaging.getPath} ...")
      valPipelineModel.save(pipelineModelStaging.getPath)

      println("\n>>> Verifying all staging outputs...")
      // 1. Verify train_tuning staging write
      if (!trainTuningStaging.exists() || !trainTuningStaging.isDirectory) {
        throw new IllegalStateException(s"[FATAL] Staging failed: ${trainTuningStaging.getPath} does not exist as a directory.")
      }
      val stagedTrainCount = spark.read.parquet(trainTuningStaging.getPath).count()
      if (stagedTrainCount != trainTuningCount) {
        throw new IllegalStateException(s"[FATAL] Staged train_tuning record count mismatch! Expected: $trainTuningCount, got: $stagedTrainCount")
      }
      println(f" [PASS] Staged train_tuning verified: $stagedTrainCount%,d records.")

      // 2. Verify val staging write
      if (!valStaging.exists() || !valStaging.isDirectory) {
        throw new IllegalStateException(s"[FATAL] Staging failed: ${valStaging.getPath} does not exist as a directory.")
      }
      val stagedValCount = spark.read.parquet(valStaging.getPath).count()
      if (stagedValCount != valCount) {
        throw new IllegalStateException(s"[FATAL] Staged val record count mismatch! Expected: $valCount, got: $stagedValCount")
      }
      println(f" [PASS] Staged val verified: $stagedValCount%,d records.")

      // 3. Verify pipeline model staging write
      if (!pipelineModelStaging.exists() || !new File(pipelineModelStaging, "metadata").exists()) {
        throw new IllegalStateException(s"[FATAL] Staging failed: PipelineModel metadata missing at ${pipelineModelStaging.getPath}")
      }
      println(" [PASS] Staged validation PipelineModel verified.")
      println(">>> All staging writes succeeded and verified.")

      // -----------------------------------------------------------------
      // Step 12: Atomic Commit to Final Destinations with Safe Rollback
      // -----------------------------------------------------------------
      println("\n=================================================================")
      println("12. COMMITTING ARTIFACTS TO FINAL DESTINATIONS                   ")
      println("=================================================================")
      val artifactsToCommit = Seq(
        ("train_tuning Parquet dataset", trainTuningStaging, targetTrainTuning),
        ("val Parquet dataset", valStaging, targetVal),
        ("validation PipelineModel", pipelineModelStaging, targetPipeline)
      )

      // Pre-commit destination collision check
      for ((name, _, target) <- artifactsToCommit) {
        if (target.exists()) {
          throw new IllegalStateException(s"[FATAL] Target destination for $name already exists at ${target.getAbsolutePath}! Aborting commit to prevent overwrite.")
        }
      }

      for ((name, staging, target) <- artifactsToCommit) {
        val parent = target.getParentFile
        if (parent != null && !parent.exists()) {
          parent.mkdirs()
        }

        try {
          Files.move(staging.toPath, target.toPath)
        } catch {
          case NonFatal(e) =>
            throw new IllegalStateException(s"Failed to commit $name from ${staging.getPath} to ${target.getPath}: ${e.getMessage}", e)
        }
        committedDestinations += target
        println(s" [COMMITTED] $name -> ${target.getPath}")
      }
      println(">>> All artifacts successfully committed to final destinations.")

      println("\n=================================================================")
      println("  FINAL VALIDATION DATA PREPARATION REPORT                       ")
      println("=================================================================")
      println(f"  * Final Schema Columns       : ${finalTrainTuningDf.columns.mkString(", ")}")
      println(f"  * Train-Tuning Records       : $trainTuningCount%,d records ($trainTuningBatchCount%,d batches)")
      println(f"  * Validation Records         : $valCount%,d records ($valBatchCount%,d batches)")
      println(f"  * Embargoed Batches Purged   : $embargoCount%,d records ($embargoBatchCount%,d batches)")
      println(f"  * Feature Dimensions         : $actualDim dimensions")
      println(f"  * Train-Tuning Parquet Output: $trainTuningOutputDir")
      println(f"  * Validation Parquet Output  : $valOutputDir")
      println(f"  * Validation Preprocessing   : $pipelineModelOutputDir")
      println(f"  * Original Train/Test Data   : PRESERVED & UNTOUCHED")
      println("=================================================================")

    } catch {
      case NonFatal(ex) =>
        hasError = true
        System.err.println(s"\n[ERROR] Exception encountered during validation data preparation: ${ex.getMessage}")
        ex.printStackTrace()

        if (committedDestinations.nonEmpty) {
          System.err.println("\n[ROLLBACK] Rolling back newly committed final outputs...")
          for (dest <- committedDestinations.reverse) {
            try {
              if (dest.exists()) {
                deleteRecursively(dest)
                System.err.println(s" [ROLLBACK] Successfully removed committed output: ${dest.getPath}")
              }
            } catch {
              case NonFatal(rbEx) =>
                System.err.println(s"[WARN] Rollback failed for ${dest.getPath}: ${rbEx.getMessage}")
            }
          }
        }
    } finally {
      println("\n>>> Cleaning up cached DataFrames and temporary resources...")
      val dfsToUnpersist: Seq[(String, DataFrame)] = Seq(
        ("rawDf", rawDf),
        ("cleanDf", cleanDf),
        ("allBatchBoundaries", allBatchBoundaries),
        ("eligibleTrainBatches", eligibleTrainBatches),
        ("eligibleTrainDf", eligibleTrainDf),
        ("trainTuningBatchKeys", trainTuningBatchKeys),
        ("valBatchKeys", valBatchKeys),
        ("embargoBatchKeys", embargoBatchKeys),
        ("trainTuningRaw", trainTuningRaw),
        ("valRaw", valRaw),
        ("embargoRaw", embargoRaw),
        ("finalTrainTuningDf", finalTrainTuningDf),
        ("finalValDf", finalValDf)
      )

      for ((name, df) <- dfsToUnpersist) {
        if (df != null) {
          try {
            df.unpersist(blocking = false)
          } catch {
            case NonFatal(_) => ()
          }
        }
      }

      if (trainTuningStaging != null && trainTuningStaging.exists()) {
        deleteRecursively(trainTuningStaging)
      }
      if (valStaging != null && valStaging.exists()) {
        deleteRecursively(valStaging)
      }
      if (pipelineModelStaging != null && pipelineModelStaging.exists()) {
        deleteRecursively(pipelineModelStaging)
      }

      if (spark != null) {
        try {
          spark.stop()
          println("SparkSession stopped cleanly.")
        } catch {
          case NonFatal(_) => ()
        }
      }
    }

    if (hasError) {
      System.exit(1)
    }
  }
}
