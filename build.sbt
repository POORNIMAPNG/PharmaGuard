name := "PharmaGuard"

version := "0.1.0"

// Scala version as required for the project environment
scalaVersion := "2.13.18"

// Spark version definition (Apache Spark 4.2.0)
val sparkVersion = "4.2.0"

// Core dependencies: Spark SQL (DataFrames, Dataset API, CSV parsing)
// and Spark MLlib (feature engineering, transformers, evaluators, ML pipelines).
// The '%%' operator automatically resolves against the Scala binary version (2.13).
libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-sql" % sparkVersion,
  "org.apache.spark" %% "spark-mllib" % sparkVersion,
  "com.fasterxml.jackson.core" % "jackson-databind" % "2.18.3",
  "com.fasterxml.jackson.module" %% "jackson-module-scala" % "2.18.3"
)

// Standard Scala compiler flags for linting and deprecation warnings
scalacOptions ++= Seq(
  "-deprecation",
  "-feature",
  "-unchecked"
)

// Explicitly set the default main class for 'sbt run'
Compile / mainClass := Some("com.pharmaguard.PharmaGuardApp")

// Fork a new JVM instance when executing 'run' or 'test'.
// Spark spawns its own threads, memory managers, and shutdown hooks;
// forking avoids classloader leaks and conflicts with sbt's own runner JVM.
fork := true

// JVM options for Java 17 / Java 21 compatibility and macOS Apple Silicon optimization.
// Java 17+ strongly encapsulates internal packages (sun.misc.Unsafe, java.nio.DirectByteBuffer)
// which Spark uses for off-heap memory and high-throughput serialization.
// The '--add-opens' flags allow Spark access without throwing IllegalAccessException.
javaOptions ++= Seq(
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
  "--add-opens=java.base/java.io=ALL-UNNAMED",
  "--add-opens=java.base/java.net=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED",
  "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
  "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED",
  "--add-opens=java.security.jgss/sun.security.krb5=ALL-UNNAMED"
)
