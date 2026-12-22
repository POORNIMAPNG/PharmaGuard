package com.pharmaguard

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.storage.StorageLevel
import java.io.File

/**
 * DatasetInspection
 *
 * Performs comprehensive Exploratory Data Analysis (EDA) and structural inspection
 * of the pharmaceutical supply chain transactions dataset using Apache Spark SQL.
 *
 * Dataset: data/raw/transactions.csv (~1,198,320 records, 33 columns)
 *
 * Key Steps:
 * 1. Initialize local SparkSession (macOS Apple Silicon optimized).
 * 2. Load CSV with headers and schema inference using Spark DataFrame API.
 * 3. Verify total record and column counts.
 * 4. Print schema and column data types.
 * 5. Display the first 5 records in tabular format.
 * 6. Calculate missing/null counts across all columns in a single Spark aggregation pass.
 * 7. Compute categorical frequency distributions for event_type, actor_type, and fraud_type.
 * 8. Analyze fraud target distributions for is_fraud_detected and is_fraud_ground_truth.
 * 9. Ensure graceful error handling and clean SparkSession shutdown in a finally block.
 */
object DatasetInspection {

  def main(args: Array[String]): Unit = {
    println("=================================================================")
    println("  PharmaGuard – Pharmaceutical Dataset Inspection (Spark SQL)    ")
    println("=================================================================")

    val dataPath = "data/raw/transactions.csv"

    // Verify dataset file exists before launching Spark
    val datasetFile = new File(dataPath)
    if (!datasetFile.exists()) {
      System.err.println(s"[ERROR] Target dataset not found at: ${datasetFile.getAbsolutePath}")
      System.err.println("Please verify that data/raw/transactions.csv exists before running.")
      System.exit(1)
    }

    // Initialize SparkSession in local mode
    // - master("local[*]"): Leverages all CPU cores on macOS Apple Silicon
    // - spark.driver.bindAddress: Binds to 127.0.0.1 to avoid macOS hostname resolution overhead
    // - spark.driver.host: Sets driver host to 127.0.0.1 to prevent Connection Refused errors
    // - spark.sql.shuffle.partitions: Set to 8 for responsive local aggregation workloads
    val spark: SparkSession = SparkSession.builder()
      .appName("PharmaGuard-DatasetInspection")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .getOrCreate()

    // Programmatically suppress verbose internal Spark engine logs
    spark.sparkContext.setLogLevel("WARN")

    var df: DataFrame = null
    var hasError: Boolean = false

    try {
      println(s"\n>>> Loading dataset from: $dataPath ...")

      // Requirement 2: Read CSV with headers and schema inference
      df = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "PERMISSIVE")
        .csv(dataPath)

      // Persist DataFrame in MEMORY_AND_DISK for efficient multi-query inspection
      df.persist(StorageLevel.MEMORY_AND_DISK)

      // Requirement 3: Print total record count
      println("\n-----------------------------------------------------------------")
      println("1. TOTAL RECORD & COLUMN COUNT")
      println("-----------------------------------------------------------------")
      val totalRecords: Long = df.count()
      val totalColumns: Int = df.columns.length
      println(f" Total Records : $totalRecords%,d")
      println(f" Total Columns : $totalColumns%d")

      // Requirement 4: Print all column names and their inferred data types
      println("\n-----------------------------------------------------------------")
      println("2. COLUMN NAMES & INFERRED DATA TYPES")
      println("-----------------------------------------------------------------")
      println(f"${"No."}%-4s | ${"Column Name"}%-28s | ${"Inferred Type"}%-16s | ${"Nullable"}%-8s")
      println("-" * 65)
      df.schema.fields.zipWithIndex.foreach { case (field, idx) =>
        println(f"${idx + 1}%-4d | ${field.name}%-28s | ${field.dataType.simpleString}%-16s | ${field.nullable}%-8b")
      }

      // Requirement 5: Display first 5 records
      println("\n-----------------------------------------------------------------")
      println("3. FIRST 5 RECORDS SAMPLE")
      println("-----------------------------------------------------------------")
      df.show(5, truncate = 25)

      // Requirement 6: Calculate missing/null counts for each column
      println("\n-----------------------------------------------------------------")
      println("4. MISSING / NULL VALUE ANALYSIS")
      println("-----------------------------------------------------------------")
      // Perform a single distributed aggregation pass across all 33 columns
      val nullCountExpressions = df.schema.fields.toSeq.map { field =>
        val colName = field.name
        val isMissing = field.dataType match {
          case DoubleType | FloatType =>
            col(colName).isNull || isnan(col(colName))
          case StringType =>
            col(colName).isNull || trim(col(colName)) === ""
          case _ =>
            col(colName).isNull
        }
        count(when(isMissing, 1)).alias(colName)
      }

      val nullCountsRow = df.select(nullCountExpressions: _*).head()

      println(f"${"Column Name"}%-28s | ${"Data Type"}%-16s | ${"Missing Count"}%-15s | ${"Missing %"}%-10s")
      println("-" * 75)
      var missingColumnCount = 0
      df.schema.fields.foreach { field =>
        val missingCount = nullCountsRow.getAs[Long](field.name)
        val missingPct = if (totalRecords > 0) (missingCount.toDouble / totalRecords) * 100.0 else 0.0
        if (missingCount > 0) missingColumnCount += 1
        println(f"${field.name}%-28s | ${field.dataType.simpleString}%-16s | ${missingCount}%-15d | ${missingPct}%6.2f%%")
      }
      println(s"\nSummary: $missingColumnCount of $totalColumns columns contain missing or empty values.")

      // Requirement 7: Frequency counts for event_type, actor_type, and fraud_type
      println("\n-----------------------------------------------------------------")
      println("5. CATEGORICAL DISTRIBUTIONS")
      println("-----------------------------------------------------------------")

      println("--> Distribution: event_type")
      df.groupBy("event_type")
        .agg(
          count("*").alias("record_count"),
          round((count("*") * 100.0) / lit(totalRecords), 2).alias("percentage")
        )
        .orderBy(desc("record_count"))
        .show(truncate = false)

      println("--> Distribution: actor_type")
      df.groupBy("actor_type")
        .agg(
          count("*").alias("record_count"),
          round((count("*") * 100.0) / lit(totalRecords), 2).alias("percentage")
        )
        .orderBy(desc("record_count"))
        .show(truncate = false)

      println("--> Distribution: fraud_type")
      df.withColumn(
          "fraud_type",
          when(col("fraud_type").isNull || trim(col("fraud_type")) === "", "[Missing / Not specified]")
            .otherwise(col("fraud_type"))
        )
        .groupBy("fraud_type")
        .agg(
          count("*").alias("record_count"),
          round((count("*") * 100.0) / lit(totalRecords), 2).alias("percentage")
        )
        .orderBy(desc("record_count"))
        .show(truncate = false)

      // Requirement 8: Counts for is_fraud_detected and is_fraud_ground_truth
      println("\n-----------------------------------------------------------------")
      println("6. FRAUD TARGET DISTRIBUTIONS")
      println("-----------------------------------------------------------------")

      println("--> Target: is_fraud_detected (Baseline Rule/System Detection Flag)")
      df.groupBy("is_fraud_detected")
        .agg(
          count("*").alias("record_count"),
          round((count("*") * 100.0) / lit(totalRecords), 2).alias("percentage")
        )
        .orderBy(desc("record_count"))
        .show(truncate = false)

      println("--> Target: is_fraud_ground_truth (Actual Ground Truth Label)")
      df.groupBy("is_fraud_ground_truth")
        .agg(
          count("*").alias("record_count"),
          round((count("*") * 100.0) / lit(totalRecords), 2).alias("percentage")
        )
        .orderBy(desc("record_count"))
        .show(truncate = false)

      println("--> Cross-Tabulation: Ground Truth vs. Detected Flag")
      df.groupBy("is_fraud_ground_truth", "is_fraud_detected")
        .agg(
          count("*").alias("record_count"),
          round((count("*") * 100.0) / lit(totalRecords), 2).alias("percentage")
        )
        .orderBy("is_fraud_ground_truth", "is_fraud_detected")
        .show(truncate = false)

      println("=================================================================")
      println("  Dataset Inspection Completed Successfully!                     ")
      println("=================================================================")

    } catch {
      case ex: Throwable =>
        hasError = true
        System.err.println(s"\n[ERROR] An exception occurred during dataset inspection: ${ex.getMessage}")
        ex.printStackTrace()
    } finally {
      // Requirement 9: Cleanly unpersist cached DataFrame and stop SparkSession
      if (df != null) {
        try {
          df.unpersist()
        } catch {
          case ex: Throwable =>
            System.err.println(s"[WARN] Failed to unpersist DataFrame: ${ex.getMessage}")
        }
      }
      spark.stop()
      println("SparkSession stopped cleanly.")
    }

    if (hasError) {
      System.exit(1)
    }
  }
}
