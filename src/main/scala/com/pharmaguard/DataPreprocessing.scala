package com.pharmaguard

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler}
import org.apache.spark.storage.StorageLevel
import java.io.File
import java.time.{Instant, LocalDateTime, ZoneOffset}
import java.time.format.DateTimeFormatter

/**
 * DataPreprocessing
 *
 * Implements Stage 2 of PharmaGuard: Spark Data Preprocessing & Feature Engineering.
 *
 * Architecture & Quality Controls:
 * 1. Loads raw transactions from data/raw/transactions.csv in PERMISSIVE mode.
 * 2. Configures Spark with UTC session time zone; uses ZoneOffset.UTC for exact timestamp calculations.
 * 3. Prints inferred schema and inspects actual raw timestamp values.
 * 4. Validates timestamp format (yyyy-MM-dd'T'HH:mm:ss) and excludes unparseable records.
 * 5. Validates target labels; discards rows with missing is_fraud_ground_truth without coercing to 0.
 * 6. Validates batch_id; discards records with null/blank batch_id before group-aware partitioning.
 * 7. Calculates approximate 80th-percentile timestamp using approxQuantile and verifies cutoff proximity.
 * 8. Preserves missingness on binary features during conversion; applies mode-imputation in ML pipeline.
 * 9. Uses parsed_ts for group-aware chronological splitting on 'batch_id' with an embargo partition.
 * 10. Verifies zero batch overlap (train intersect test = 0) and partition account integrity.
 * 11. Fits the Spark ML pipeline (Imputer, Scaler, Encoders, Assemblers) exclusively on Training Data.
 * 12. Ensures target, batch ID, timestamp, and excluded columns never enter the feature vector.
 * 13. Exports the fitted PipelineModel to models/preprocessing_pipeline for model inference reuse.
 * 14. Exports processed training and test datasets to data/processed/ in Parquet format.
 */
object DataPreprocessing {

  def main(args: Array[String]): Unit = {
    println("=================================================================")
    println("  PharmaGuard – Spark Data Preprocessing & Feature Engineering   ")
    println("=================================================================")

    val dataPath = "data/raw/transactions.csv"
    val processedBaseDir = "data/processed"
    val trainOutputDir = s"$processedBaseDir/train"
    val testOutputDir = s"$processedBaseDir/test"
    val pipelineModelOutputDir = "models/preprocessing_pipeline"
    val timestampFormat = "yyyy-MM-dd'T'HH:mm:ss"
    val cutoffTimestampStr = "2025-11-20T00:00:00"

    // Verify raw dataset file exists before starting Spark
    val datasetFile = new File(dataPath)
    if (!datasetFile.exists()) {
      System.err.println(s"[ERROR] Target dataset not found at: ${datasetFile.getAbsolutePath}")
      System.exit(1)
    }

    // Initialize local SparkSession matching macOS Apple Silicon configuration
    // Configured with UTC session timeZone for consistent timestamp evaluations
    val spark: SparkSession = SparkSession.builder()
      .appName("PharmaGuard-DataPreprocessing")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    var rawDf: DataFrame = null
    var trainRaw: DataFrame = null
    var testRaw: DataFrame = null
    var hasError: Boolean = false

    try {
      println(s"\n>>> Loading raw transactions from: $dataPath ...")

      // Load CSV in PERMISSIVE mode so malformed rows are not silently dropped
      rawDf = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "PERMISSIVE")
        .csv(dataPath)

      rawDf.persist(StorageLevel.MEMORY_AND_DISK)
      val totalRawRecords = rawDf.count()
      println(f"Loaded total raw transactions: $totalRawRecords%,d")

      // -----------------------------------------------------------------
      // Step 1: Print Schema & Inspect Actual Raw Timestamp Values
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("1. INFERRED SPARK SCHEMA & RAW TIMESTAMP VALUES")
      println("-----------------------------------------------------------------")
      rawDf.printSchema()

      println("\nSample Raw Timestamp Values:")
      rawDf.select("timestamp").show(5, truncate = false)

      // -----------------------------------------------------------------
      // Step 2: Validate Target Labels (is_fraud_ground_truth)
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("2. TARGET LABEL VALIDATION (is_fraud_ground_truth)")
      println("-----------------------------------------------------------------")
      val missingTargetCount = rawDf.filter(col("is_fraud_ground_truth").isNull).count()
      println(f" - Records with missing target labels: $missingTargetCount%,d (excluded)")

      // Exclude rows with missing target labels; never convert a missing target into legitimate (0.0)
      val validTargetDf = rawDf.filter(col("is_fraud_ground_truth").isNotNull)
        .withColumn(
          "label",
          when(col("is_fraud_ground_truth") === true, 1.0)
            .when(col("is_fraud_ground_truth") === false, 0.0)
        )

      // -----------------------------------------------------------------
      // Step 3: Parse & Validate Timestamps
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("3. TIMESTAMP PARSING & DERIVED TIME FEATURES")
      println("-----------------------------------------------------------------")
      println(s"Using Timestamp Format: $timestampFormat (UTC)")

      val withTimeDf = validTargetDf
        .withColumn("parsed_ts", to_timestamp(col("timestamp"), timestampFormat))

      val invalidTimestampCount = withTimeDf.filter(col("parsed_ts").isNull).count()
      println(f" - Records with invalid/unparseable timestamps: $invalidTimestampCount%,d (excluded from split)")

      val validDataDf = withTimeDf.filter(col("parsed_ts").isNotNull)
        .withColumn("hour_of_day", hour(col("parsed_ts")).cast(DoubleType))
        .withColumn("day_of_week", dayofweek(col("parsed_ts")).cast(DoubleType))
        // dayofweek in Spark: 1 = Sunday, 7 = Saturday
        .withColumn("is_weekend", when(col("day_of_week").isin(1.0, 7.0), 1.0).otherwise(0.0))

      // -----------------------------------------------------------------
      // Step 4: Standardize Features & Preserve Binary Missingness
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("4. FEATURE PREPARATION & BINARY MISSINGNESS PRESERVATION")
      println("-----------------------------------------------------------------")
      val binaryCols = Array(
        "is_cross_border",
        "customs_event",
        "qr_verified",
        "rfid_scanned",
        "seal_intact",
        "door_open"
      )

      var cleanDf = validDataDf
      // For binary features: preserve missingness as null; do not arbitrarily coerce null to 0.0
      for (bCol <- binaryCols) {
        cleanDf = cleanDf.withColumn(
          s"${bCol}_bin",
          when(col(bCol) === true, 1.0)
            .when(col(bCol) === false, 0.0)
            .otherwise(lit(null).cast(DoubleType))
        )
      }

      // Explicitly cast continuous numerical features to DoubleType for Spark ML Imputer compatibility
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

      // Clean Categorical text values: replace null or blank with 'UNKNOWN'
      val catCols = Array("country", "event_type", "actor_type", "actor_country")
      for (cCol <- catCols) {
        cleanDf = cleanDf.withColumn(
          s"${cCol}_clean",
          when(col(cCol).isNull || trim(col(cCol)) === "", "UNKNOWN").otherwise(trim(col(cCol)))
        )
      }

      // -----------------------------------------------------------------
      // Step 5: Validate batch_id & Establish Final Eligible Dataset
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("5. BATCH ID VALIDATION & ELIGIBLE DATASET FILTERING             ")
      println("-----------------------------------------------------------------")
      val missingBatchIdCount = cleanDf.filter(col("batch_id").isNull || trim(col("batch_id")) === "").count()
      println(f" - Records with missing/blank batch_id: $missingBatchIdCount%,d (excluded from group split)")

      val eligibleDf = cleanDf.filter(col("batch_id").isNotNull && trim(col("batch_id")) =!= "")
      val eligibleRecordCount = eligibleDf.count()
      println(f"Final eligible records for group-aware partitioning: $eligibleRecordCount%,d")

      // -----------------------------------------------------------------
      // Step 6: Cutoff Verification via approxQuantile & Group-Aware Split
      // -----------------------------------------------------------------
      println("\n=================================================================")
      println("6. CUTOFF VERIFICATION & GROUP-AWARE CHRONOLOGICAL SPLIT         ")
      println("=================================================================")

      // Calculate approximate 80th-percentile timestamp using Spark approxQuantile on unix epoch
      println(">>> Calculating approximate 80th-percentile timestamp using approxQuantile...")
      val tsQuantiles = eligibleDf
        .withColumn("ts_epoch_sec", unix_timestamp(col("parsed_ts")).cast(DoubleType))
        .stat
        .approxQuantile("ts_epoch_sec", Array(0.80), 0.001)

      val p80EpochSec = tsQuantiles.head.toLong
      val tsFormatter = DateTimeFormatter.ofPattern(timestampFormat)
      // Formatted strictly using ZoneOffset.UTC
      val p80TimestampStr = LocalDateTime.ofInstant(Instant.ofEpochSecond(p80EpochSec), ZoneOffset.UTC)
        .format(tsFormatter)

      val cutoffEpochSec = LocalDateTime.parse(cutoffTimestampStr, tsFormatter)
        .toEpochSecond(ZoneOffset.UTC)

      val diffHours = Math.abs(p80EpochSec - cutoffEpochSec).toDouble / 3600.0

      println(f" - Calculated approximate 80th-percentile timestamp : $p80TimestampStr (UTC)")
      println(f" - Configured candidate cutoff timestamp            : $cutoffTimestampStr (UTC)")
      println(f" - Discrepancy between cutoff & p80                 : $diffHours%.1f hours")
      if (diffHours <= 24.0) {
        println(" - Cutoff verification: Candidate cutoff aligns closely with the 80th percentile (within 24 hours).")
      } else {
        println(f" - Cutoff verification: Candidate cutoff deviates from p80 by $diffHours%.1f hours.")
      }

      // Compute min and max event timestamps per batch using parsed_ts
      val batchBoundaries = eligibleDf
        .groupBy("batch_id")
        .agg(
          min("parsed_ts").alias("batch_min_time"),
          max("parsed_ts").alias("batch_max_time"),
          count("*").alias("batch_record_count")
        )

      val cutoffTsCol = to_timestamp(lit(cutoffTimestampStr), timestampFormat)

      // Group-Aware Partitioning:
      // - Past batches: all events completed before cutoff -> Training
      // - Future batches: all events start on or after cutoff -> Testing
      // - Boundary batches: straddle cutoff -> Embargo buffer (purged to guarantee 0% batch overlap)
      val pastBatchKeys = batchBoundaries.filter(col("batch_max_time") < cutoffTsCol).select("batch_id")
      val futureBatchKeys = batchBoundaries.filter(col("batch_min_time") >= cutoffTsCol).select("batch_id")
      val boundaryBatchKeys = batchBoundaries.filter(
        col("batch_min_time") < cutoffTsCol && col("batch_max_time") >= cutoffTsCol
      ).select("batch_id")

      val pastBatchCount = pastBatchKeys.count()
      val futureBatchCount = futureBatchKeys.count()
      val boundaryBatchCount = boundaryBatchKeys.count()
      val totalBatches = batchBoundaries.count()

      println(f"\n - Strict Past Batches   (all events < cutoff) : $pastBatchCount%,d batches")
      println(f" - Strict Future Batches (all events >= cutoff): $futureBatchCount%,d batches")
      println(f" - Boundary Batches      (cross cutoff boundary): $boundaryBatchCount%,d batches (embargo buffer)")
      println(f" - Total Unique Batches  : $totalBatches%,d batches")

      // Partition dataset by joining with batch partition keys
      trainRaw = eligibleDf.join(pastBatchKeys, Seq("batch_id"), "inner")
      testRaw = eligibleDf.join(futureBatchKeys, Seq("batch_id"), "inner")
      val embargoRaw = eligibleDf.join(boundaryBatchKeys, Seq("batch_id"), "inner")

      trainRaw.persist(StorageLevel.MEMORY_AND_DISK)
      testRaw.persist(StorageLevel.MEMORY_AND_DISK)

      val trainCount = trainRaw.count()
      val testCount = testRaw.count()
      val embargoCount = embargoRaw.count()

      val trainFraudCount = trainRaw.filter(col("label") === 1.0).count()
      val testFraudCount = testRaw.filter(col("label") === 1.0).count()
      val embargoFraudCount = embargoRaw.filter(col("label") === 1.0).count()

      val trainFraudPct = if (trainCount > 0) (trainFraudCount.toDouble / trainCount) * 100.0 else 0.0
      val testFraudPct = if (testCount > 0) (testFraudCount.toDouble / testCount) * 100.0 else 0.0
      val embargoFraudPct = if (embargoCount > 0) (embargoFraudCount.toDouble / embargoCount) * 100.0 else 0.0

      println("\n-----------------------------------------------------------------")
      println("  Partition Verification & Fraud Distribution                    ")
      println("-----------------------------------------------------------------")
      println(f" Training Set : $trainCount%,d records (${(trainCount.toDouble / eligibleRecordCount) * 100.0}%5.2f%%) | Batches: $pastBatchCount%,d | Fraud: $trainFraudCount%,d ($trainFraudPct%5.2f%%)")
      println(f" Testing Set  : $testCount%,d records (${(testCount.toDouble / eligibleRecordCount) * 100.0}%5.2f%%) | Batches: $futureBatchCount%,d | Fraud: $testFraudCount%,d ($testFraudPct%5.2f%%)")
      println(f" Embargo Set  : $embargoCount%,d records (${(embargoCount.toDouble / eligibleRecordCount) * 100.0}%5.2f%%) | Batches: $boundaryBatchCount%,d | Fraud: $embargoFraudCount%,d ($embargoFraudPct%5.2f%%)")

      // Verification: All eligible records must be accounted for
      val partitionSum = trainCount + testCount + embargoCount
      println(f"\n Partition Sum Check: $partitionSum%,d / $eligibleRecordCount%,d eligible records accounted for.")
      if (partitionSum != eligibleRecordCount) {
        throw new IllegalStateException(s"[ERROR] Partition sum mismatch! Expected $eligibleRecordCount, got $partitionSum")
      }

      // Verification: Zero batch overlap assertion
      val batchOverlapCount = trainRaw.select("batch_id").intersect(testRaw.select("batch_id")).count()
      println(f" Batch Overlap Check: $batchOverlapCount%,d batches overlapping between train and test.")
      if (batchOverlapCount > 0) {
        throw new IllegalStateException(s"[ERROR] Detected $batchOverlapCount overlapping batches between train and test!")
      }

      // -----------------------------------------------------------------
      // Step 7: Spark ML Feature Engineering Pipeline
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("7. SPARK ML FEATURE ENGINEERING PIPELINE                         ")
      println("-----------------------------------------------------------------")
      println(">>> Constructing transformation pipeline stages...")

      // 1. Continuous Numerical Imputation (median strategy fitted on Training Set only)
      val numColsImputed = numColsToImpute.map(_ + "_imp")
      val numImputer = new Imputer()
        .setInputCols(numColsToImpute)
        .setOutputCols(numColsImputed)
        .setStrategy("median")

      // 2. Binary Feature Imputation (mode strategy fitted on Training Set only)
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
      // Combines: scaled continuous & time (12) + mode-imputed binaries (6) + is_weekend (1) + one-hot categoricals (4)
      // Exactly represents all 23 approved features; NEVER includes target, batch_id, timestamp, or excluded columns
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

      // Fit pipeline STRICTLY on Training Set to prevent lookahead/evaluation leakage
      println(">>> Fitting pipeline exclusively on Training Data...")
      val pipelineModel = pipeline.fit(trainRaw)

      // Save fitted PipelineModel to models/preprocessing_pipeline for future prediction reuse
      println(s">>> Saving fitted PipelineModel to: $pipelineModelOutputDir ...")
      pipelineModel.write.overwrite().save(pipelineModelOutputDir)
      println("Saved fitted PipelineModel successfully.")

      // Transform Training and Testing datasets
      println(">>> Transforming Training and Testing datasets...")
      val processedTrainFull = pipelineModel.transform(trainRaw)
      val processedTestFull = pipelineModel.transform(testRaw)

      // Select final schema: metadata (batch_id, timestamp), target (label), and feature vector (features)
      val finalTrainDf = processedTrainFull.select(col("batch_id"), col("timestamp"), col("label"), col("features"))
      val finalTestDf = processedTestFull.select(col("batch_id"), col("timestamp"), col("label"), col("features"))

      // -----------------------------------------------------------------
      // Step 8: Export Processed Datasets to data/processed/ (Parquet)
      // -----------------------------------------------------------------
      println("\n-----------------------------------------------------------------")
      println("8. EXPORT PROCESSED DATASETS TO PARQUET                          ")
      println("-----------------------------------------------------------------")

      finalTrainDf.write
        .mode("overwrite")
        .parquet(trainOutputDir)
      println(s"Saved processed training data to: $trainOutputDir")

      finalTestDf.write
        .mode("overwrite")
        .parquet(testOutputDir)
      println(s"Saved processed testing data to: $testOutputDir")

      println("\n=================================================================")
      println("  Data Preprocessing & Feature Engineering Completed!            ")
      println("=================================================================")

    } catch {
      case ex: Throwable =>
        hasError = true
        System.err.println(s"\n[ERROR] Exception during data preprocessing: ${ex.getMessage}")
        ex.printStackTrace()
    } finally {
      if (trainRaw != null) { try { trainRaw.unpersist() } catch { case _: Throwable => () } }
      if (testRaw != null) { try { testRaw.unpersist() } catch { case _: Throwable => () } }
      if (rawDf != null) { try { rawDf.unpersist() } catch { case _: Throwable => () } }
      spark.stop()
      println("SparkSession stopped cleanly.")
    }

    if (hasError) {
      System.exit(1)
    }
  }
}
