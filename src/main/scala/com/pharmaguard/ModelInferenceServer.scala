
package com.pharmaguard

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.scala.DefaultScalaModule
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types.DoubleType
import org.apache.spark.ml.PipelineModel
import org.apache.spark.ml.classification.GBTClassificationModel

import com.sun.net.httpserver.{HttpExchange, HttpHandler, HttpServer}

import java.net.InetSocketAddress
import java.io.{InputStream, OutputStream}
import java.nio.charset.StandardCharsets

object ModelInferenceServer {

  private val mapper = new ObjectMapper()
  .registerModule(DefaultScalaModule)

  def main(args: Array[String]): Unit = {

    val projectRoot = new java.io.File(".").getCanonicalFile

    val spark = SparkSession.builder()
      .appName("PharmaGuard-Inference-Server")
      .master("local[*]")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    println("Loading PharmaGuard models...")

    val pipeline = PipelineModel.load(
      new java.io.File(projectRoot, "models/preprocessing_pipeline").getPath
    )

    val model = GBTClassificationModel.load(
      new java.io.File(projectRoot, "models/tuned/best_overall_model").getPath
    )

    println("Preprocessing pipeline loaded.")
    println("GBT model loaded.")
    println("Starting HTTP inference server...")

    val server = HttpServer.create(new InetSocketAddress("127.0.0.1", 9000), 0)

    server.createContext("/health", new HttpHandler {
      override def handle(exchange: HttpExchange): Unit = {
        sendJson(exchange, 200, Map(
          "status" -> "healthy",
          "service" -> "PharmaGuard Model Inference",
          "model_loaded" -> true
        ))
      }
    })

    server.createContext("/predict", new HttpHandler {
      override def handle(exchange: HttpExchange): Unit = {

        if (exchange.getRequestMethod != "POST") {
          sendJson(exchange, 405, Map("error" -> "POST method required"))
          return
        }

        try {
          val input = mapper.readTree(readBody(exchange.getRequestBody))

          val fields = Seq(
            "country", "event_type", "actor_type", "actor_country",
            "leg", "temperature", "humidity", "gps_lat", "gps_lng",
            "weight", "battery_level", "gps_deviation_km",
            "batch_tx_index", "rolling_excursion_rate",
            "is_cross_border", "customs_event", "qr_verified",
            "rfid_scanned", "seal_intact", "door_open", "timestamp"
          )

          val missing = fields.filterNot(input.has)

          if (missing.nonEmpty) {
            sendJson(exchange, 400, Map(
              "error" -> "Missing required fields",
              "missing_fields" -> missing
            ))
            return
          }

          val raw = spark.read.json(
            spark.sparkContext.parallelize(Seq(input.toString))
          )

          val binaryColumns = Seq(
            "is_cross_border", "customs_event", "qr_verified",
            "rfid_scanned", "seal_intact", "door_open"
          )

          val numericColumns = Seq(
            "leg", "temperature", "humidity", "gps_lat", "gps_lng",
            "weight", "battery_level", "gps_deviation_km",
            "batch_tx_index", "rolling_excursion_rate"
          )

          val categoricalColumns = Seq(
            "country", "event_type", "actor_type", "actor_country"
          )

          var prepared = raw.withColumn(
            "parsed_ts",
            to_timestamp(col("timestamp"), "yyyy-MM-dd'T'HH:mm:ss")
          )

          prepared = prepared
            .withColumn("hour_of_day", hour(col("parsed_ts")).cast(DoubleType))
            .withColumn("day_of_week", dayofweek(col("parsed_ts")).cast(DoubleType))
            .withColumn(
              "is_weekend",
              when(col("day_of_week").isin(1.0, 7.0), 1.0).otherwise(0.0)
            )

          binaryColumns.foreach { name =>
            prepared = prepared.withColumn(
              s"${name}_bin",
              when(lower(col(name).cast("string")).isin("true", "1"), 1.0)
                .when(lower(col(name).cast("string")).isin("false", "0"), 0.0)
                .otherwise(null).cast(DoubleType)
            )
          }

          numericColumns.foreach { name =>
            prepared = prepared.withColumn(name, col(name).cast(DoubleType))
          }

          categoricalColumns.foreach { name =>
            prepared = prepared.withColumn(
              s"${name}_clean",
              when(
                col(name).isNull || trim(col(name).cast("string")) === "",
                "UNKNOWN"
              ).otherwise(trim(col(name).cast("string")))
            )
          }

          val transformed = pipeline.transform(prepared)
          val scored = model.transform(transformed).select(
            "probability", "prediction"
          ).first()

          val probability = scored.getAs[org.apache.spark.ml.linalg.Vector](
            "probability"
          )(1)

          val prediction = if (probability >= 0.30) 1 else 0

          val risk =
            if (probability >= 0.70) "HIGH"
            else if (probability >= 0.30) "MEDIUM"
            else "LOW"

          sendJson(exchange, 200, Map(
            "fraud_probability" -> probability,
            "fraud_probability_percent" -> (probability * 100.0),
            "threshold" -> 0.30,
            "prediction" -> prediction,
            "risk_level" -> risk,
            "decision" -> (if (prediction == 1) "FLAGGED" else "NOT_FLAGGED")
          ))

        } catch {
          case error: Exception =>
            error.printStackTrace()
            sendJson(exchange, 400, Map(
              "error" -> Option(error.getMessage).getOrElse("Prediction failed")
            ))
        }
      }
    })

    server.setExecutor(null)
    server.start()

    println("==========================================")
    println(" PHARMAGUARD INFERENCE SERVER IS RUNNING")
    println(" Health:  http://127.0.0.1:9000/health")
    println(" Predict: http://127.0.0.1:9000/predict")
    println("==========================================")

    Runtime.getRuntime.addShutdownHook(new Thread(() => {
      server.stop(0)
      spark.stop()
      println("PharmaGuard inference server stopped.")
    }))
  }

  private def readBody(input: InputStream): String = {
    new String(input.readAllBytes(), StandardCharsets.UTF_8)
  }

  private def sendJson(
    exchange: HttpExchange,
    status: Int,
    data: Any
  ): Unit = {
    val response = mapper.writeValueAsBytes(data)
    exchange.getResponseHeaders.set("Content-Type", "application/json")
    exchange.sendResponseHeaders(status, response.length)

    val output: OutputStream = exchange.getResponseBody
    output.write(response)
    output.close()
  }
}
