package com.pharmaguard

import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.PipelineModel
import org.apache.spark.ml.classification.GBTClassificationModel

object PharmaGuardApp {

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("PharmaGuard-Model-Inference")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    try {
      println("\n==============================================")
      println("       PHARMAGUARD MODEL LOADING TEST")
      println("==============================================")

      val pipelinePath = "models/preprocessing_pipeline"
      val modelPath = "models/tuned/best_overall_model"

      println("\nLoading preprocessing pipeline...")

      val pipeline = PipelineModel.load(pipelinePath)

      println("Preprocessing pipeline loaded successfully!")
      println(s"Pipeline stages: ${pipeline.stages.length}")

      println("\nLoading trained GBT model...")

      val model = GBTClassificationModel.load(modelPath)

      println("GBT model loaded successfully!")
      println(s"Number of trees: ${model.getNumTrees}")
      println(s"Maximum depth: ${model.getMaxDepth}")
      println(s"Maximum iterations: ${model.getMaxIter}")
      println(s"Feature count: ${model.numFeatures}")

      require(model.numFeatures == 43,
        "Unexpected feature count. Expected 43.")

      println("\n==============================================")
      println("       MODEL LOADING TEST PASSED")
      println("==============================================")

    } finally {
      spark.stop()
      println("\nSparkSession stopped cleanly.")
    }
  }
}