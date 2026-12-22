package com.pharmaguard

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.ml.PipelineModel
import org.apache.spark.ml.classification.GBTClassificationModel
import org.apache.spark.ml.linalg.Vector

object ModelPredictionTest {

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("PharmaGuard-Real-Transaction-Prediction")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    try {
      println("\nLoading saved models...")

      val pipeline =
        PipelineModel.load("models/preprocessing_pipeline")

      val model =
        GBTClassificationModel.load("models/tuned/best_overall_model")

      println("Both models loaded successfully!")

      println("\nReading actual transaction from CSV...")

      val rawDF = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "PERMISSIVE")
        .csv("data/raw/transactions.csv")

      val sampleDF = rawDF.limit(1)

      val timestampFormat = "yyyy-MM-dd'T'HH:mm:ss"

      var inputDF = sampleDF
        .withColumn(
          "parsed_ts",
          to_timestamp(col("timestamp"), timestampFormat)
        )
        .withColumn(
          "hour_of_day",
          hour(col("parsed_ts")).cast(DoubleType)
        )
        .withColumn(
          "day_of_week",
          dayofweek(col("parsed_ts")).cast(DoubleType)
        )
        .withColumn(
          "is_weekend",
          when(col("day_of_week").isin(1.0, 7.0), 1.0)
            .otherwise(0.0)
        )

      val binaryCols = Array(
        "is_cross_border",
        "customs_event",
        "qr_verified",
        "rfid_scanned",
        "seal_intact",
        "door_open"
      )

      for (bCol <- binaryCols) {
        inputDF = inputDF.withColumn(
          s"${bCol}_bin",
          when(col(bCol) === true, 1.0)
            .when(col(bCol) === false, 0.0)
            .otherwise(lit(null).cast(DoubleType))
        )
      }

      val numericCols = Array(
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

      for (nCol <- numericCols) {
        inputDF = inputDF.withColumn(
          nCol,
          col(nCol).cast(DoubleType)
        )
      }

      val categoricalCols = Array(
        "country",
        "event_type",
        "actor_type",
        "actor_country"
      )

      for (cCol <- categoricalCols) {
        inputDF = inputDF.withColumn(
          s"${cCol}_clean",
          when(
            col(cCol).isNull || trim(col(cCol)) === "",
            "UNKNOWN"
          ).otherwise(trim(col(cCol)))
        )
      }

      require(
        inputDF.filter(col("parsed_ts").isNotNull).count() == 1,
        "Selected transaction has an invalid timestamp."
      )

      println("\nActual transaction selected:")

      sampleDF.select(
        "batch_id",
        "timestamp",
        "country",
        "event_type",
        "temperature",
        "qr_verified"
      ).show(false)

      println("\nApplying saved preprocessing pipeline...")

      val processedDF = pipeline.transform(inputDF)

      println("Preprocessing completed!")

      println("\nRunning GBT fraud prediction...")

      val predictions = model.transform(processedDF)

      val result = predictions.select("probability").head()

      val probability =
        result.getAs[Vector]("probability")(1)

      val threshold = 0.30
      val prediction = if (probability >= threshold) 1 else 0

      println("\n======================================")
      println("  PHARMAGUARD REAL TRANSACTION RESULT")
      println("======================================")

      println(f"Fraud risk probability: ${probability * 100}%.2f%%")
      println(f"Decision threshold: ${threshold * 100}%.0f%%")
      println(s"Prediction: $prediction")

      println(
        if (prediction == 1)
          "Result: HIGH RISK - FLAG FOR REVIEW"
        else
          "Result: LOWER RISK - NOT FLAGGED"
      )

      println("======================================")
      println(" REAL TRANSACTION PREDICTION PASSED")
      println("======================================")

    } finally {
      spark.stop()
      println("\nSparkSession stopped cleanly.")
    }
  }
}