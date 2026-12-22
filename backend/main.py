
from pathlib import Path

import duckdb
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="PharmaGuard API",
    description="Pharmaceutical Supply Chain Fraud Detection API",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
       "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "transactions.csv"

# Escape the path for use as a SQL string literal.
CSV_PATH = str(DATASET_PATH).replace("'", "''")

def query_dataset(sql: str, params=None):
    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Dataset not found: {DATASET_PATH}"
        )

    try:
        with duckdb.connect() as connection:
            return connection.execute(
                sql, params or []
            ).fetchall()
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset query failed: {str(error)}"
        )


def csv_table():
    return f"read_csv_auto('{CSV_PATH}', header=true)"


@app.get("/")
def home():
    return {
        "message": "PharmaGuard API is running",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "PharmaGuard Backend",
        "dataset_available": DATASET_PATH.exists()
    }


@app.get("/api/metrics")
def get_model_metrics():
    return {
        "project": "PharmaGuard",
        "dataset": {
            "total_records": 1198320,
            "fraud_records": 125936,
            "fraud_percentage": 10.51
        },
        "model": {
            "name": "Tuned Gradient Boosted Trees",
            "threshold": 0.30,
            "feature_count": 43
        },
        "test_performance": {
            "total_records": 229760,
            "precision": 68.08,
            "recall": 47.13,
            "f1_score": 0.5570,
            "roc_auc": 0.8492,
            "pr_auc": 0.5940,
            "accuracy": 92.21
        },
        "confusion_matrix": {
            "true_negative": 200614,
            "false_positive": 5274,
            "false_negative": 12621,
            "true_positive": 11251
        }
    }


@app.get("/api/fraud-analytics")
def get_fraud_analytics():
    return {
        "total_records": 1198320,
        "legitimate_records": 1072384,
        "fraudulent_records": 125936,
        "fraud_types": [
            {"type": "Counterfeit", "count": 44208},
            {"type": "Diversion", "count": 20608},
            {"type": "Fake QR", "count": 16264},
            {"type": "Temperature Violation", "count": 11544},
            {"type": "Tampering", "count": 10976},
            {"type": "Unauthorized Manufacturer", "count": 8992},
            {"type": "Duplicate Batch", "count": 5888},
            {"type": "Theft", "count": 4496},
            {"type": "Relabeling", "count": 2960}
        ]
    }


TRANSACTION_COLUMNS = """
    batch_id,
    country,
    event_type,
    leg,
    timestamp,
    actor_id,
    actor_type,
    actor_country,
    temperature,
    gps_deviation_km,
    qr_verified,
    rfid_scanned,
    is_fraud_ground_truth,
    fraud_type,
    is_fraud_detected
"""


def build_transaction_filters(
    search: str | None,
    event_type: str | None,
    fraud_only: bool,
    detected_only: bool
):
    conditions = []
    params = []

    if search:
        conditions.append("""
            (
                CAST(batch_id AS VARCHAR) ILIKE ?
                OR CAST(actor_id AS VARCHAR) ILIKE ?
                OR CAST(event_type AS VARCHAR) ILIKE ?
                OR CAST(country AS VARCHAR) ILIKE ?
            )
        """)
        term = f"%{search}%"
        params.extend([term, term, term, term])

    if event_type:
        conditions.append("event_type = ?")
        params.append(event_type)

    if fraud_only:
        conditions.append(
            "TRY_CAST(is_fraud_ground_truth AS INTEGER) = 1"
        )

    if detected_only:
        conditions.append(
            "TRY_CAST(is_fraud_detected AS INTEGER) = 1"
        )

    where_clause = (
        " WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    return where_clause, params


def transaction_dict(row):
    keys = [
        "batch_id", "country", "event_type", "leg",
        "timestamp", "actor_id", "actor_type",
        "actor_country", "temperature", "gps_deviation_km",
        "qr_verified", "rfid_scanned",
        "is_fraud_ground_truth", "fraud_type",
        "is_fraud_detected"
    ]
    return dict(zip(keys, row))


@app.get("/api/transactions")
def get_transactions(
    search: str | None = None,
    event_type: str | None = None,
    fraud_only: bool = False,
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100)
):
    where, params = build_transaction_filters(
        search, event_type, fraud_only, False
    )

    offset = (page - 1) * limit

    count_sql = f"""
        SELECT COUNT(*)
        FROM {csv_table()}
        {where}
    """

    rows_sql = f"""
        SELECT {TRANSACTION_COLUMNS}
        FROM {csv_table()}
        {where}
        LIMIT ? OFFSET ?
    """

    total = query_dataset(count_sql, params)[0][0]
    rows = query_dataset(
        rows_sql, params + [limit, offset]
    )

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "total_pages": (total + limit - 1) // limit,
        "transactions": [transaction_dict(row) for row in rows]
    }


@app.get("/api/investigations")
def get_investigations(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    search: str | None = None
):
    # These are records marked as detected by the dataset's
    # regulator/interception field, not model predictions.
    where, params = build_transaction_filters(
        search, None, False, True
    )

    offset = (page - 1) * limit

    count_sql = f"""
        SELECT COUNT(*)
        FROM {csv_table()}
        {where}
    """

    rows_sql = f"""
        SELECT {TRANSACTION_COLUMNS}
        FROM {csv_table()}
        {where}
        ORDER BY timestamp DESC
        LIMIT ? OFFSET ?
    """

    total = query_dataset(count_sql, params)[0][0]
    rows = query_dataset(
        rows_sql, params + [limit, offset]
    )

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "total_pages": (total + limit - 1) // limit,
        "note": "Dataset regulator-detected records; not GBT model predictions.",
        "investigations": [transaction_dict(row) for row in rows]
    }


@app.get("/api/model-performance")
def get_model_performance():
    metrics = get_model_metrics()

    return {
        "model": metrics["model"],
        "test_performance": metrics["test_performance"],
        "confusion_matrix": metrics["confusion_matrix"],
        "evaluation_method": (
            "Independent chronological held-out test evaluation"
        )
    }


@app.get("/api/event-types")
def get_event_types():
    sql = f"""
        SELECT DISTINCT event_type
        FROM {csv_table()}
        ORDER BY event_type
    """

    rows = query_dataset(sql)

    return {
        "event_types": [row[0] for row in rows]
    }

@app.get("/api/cold-chain")
def get_cold_chain(
    min_temperature: float = Query(2.0),
    max_temperature: float = Query(8.0),
    limit: int = Query(100, ge=1, le=500)
):
    if min_temperature >= max_temperature:
        raise HTTPException(
            status_code=400,
            detail="Minimum temperature must be lower than maximum temperature"
        )

    table = csv_table()

    summary_sql = f"""
        SELECT
            COUNT(*) AS total_readings,
            ROUND(AVG(TRY_CAST(temperature AS DOUBLE)), 2),
            ROUND(MIN(TRY_CAST(temperature AS DOUBLE)), 2),
            ROUND(MAX(TRY_CAST(temperature AS DOUBLE)), 2),
            COUNT(*) FILTER (
                WHERE TRY_CAST(temperature AS DOUBLE) < ?
                   OR TRY_CAST(temperature AS DOUBLE) > ?
            ) AS excursions,
            ROUND(AVG(TRY_CAST(humidity AS DOUBLE)), 2)
        FROM {table}
        WHERE TRY_CAST(temperature AS DOUBLE) IS NOT NULL
    """

    summary = query_dataset(
        summary_sql,
        [min_temperature, max_temperature]
    )[0]

    readings_sql = f"""
        SELECT
            CAST(batch_id AS VARCHAR),
            CAST(sensor_id AS VARCHAR),
            CAST(timestamp AS VARCHAR),
            CAST(country AS VARCHAR),
            TRY_CAST(temperature AS DOUBLE),
            TRY_CAST(humidity AS DOUBLE),
            CAST(event_type AS VARCHAR)
        FROM {table}
        WHERE TRY_CAST(temperature AS DOUBLE) IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT ?
    """

    rows = query_dataset(readings_sql, [limit])

    readings = []

    for row in rows:
        temperature = row[4]

        readings.append({
            "batch_id": row[0],
            "sensor_id": row[1],
            "timestamp": row[2],
            "country": row[3],
            "temperature": temperature,
            "humidity": row[5],
            "event_type": row[6],
            "status": (
                "EXCURSION"
                if temperature < min_temperature
                or temperature > max_temperature
                else "NORMAL"
            )
        })

    return {
        "reference_temperature_range": {
            "minimum": min_temperature,
            "maximum": max_temperature
        },
        "summary": {
            "total_readings": summary[0],
            "average_temperature": summary[1],
            "minimum_temperature": summary[2],
            "maximum_temperature": summary[3],
            "temperature_excursions": summary[4],
            "average_humidity": summary[5]
        },
        "readings": readings,
        "note": (
            "Temperature range is configurable for demonstration. "
            "It is not a universal pharmaceutical storage standard."
        )
    }

@app.get("/api/shipment-activity")
def get_shipment_activity(
    search: str | None = None,
    event_type: str | None = None,
    limit: int = Query(50, ge=1, le=200)
):
    conditions = []
    params = []

    if search:
        conditions.append("""
            (
                CAST(batch_id AS VARCHAR) ILIKE ?
                OR CAST(country AS VARCHAR) ILIKE ?
                OR CAST(actor_id AS VARCHAR) ILIKE ?
            )
        """)
        term = f"%{search}%"
        params.extend([term, term, term])

    if event_type:
        conditions.append("event_type = ?")
        params.append(event_type)

    where = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    sql = f"""
        SELECT
            CAST(batch_id AS VARCHAR),
            CAST(country AS VARCHAR),
            CAST(event_type AS VARCHAR),
            TRY_CAST(leg AS INTEGER),
            CAST(timestamp AS VARCHAR),
            CAST(actor_id AS VARCHAR),
            CAST(actor_type AS VARCHAR),
            TRY_CAST(temperature AS DOUBLE),
            TRY_CAST(humidity AS DOUBLE),
            TRY_CAST(gps_lat AS DOUBLE),
            TRY_CAST(gps_lng AS DOUBLE)
        FROM {csv_table()}
        {where}
        ORDER BY timestamp DESC
        LIMIT ?
    """

    rows = query_dataset(sql, params + [limit])

    return {
        "total_returned": len(rows),
        "activities": [
            {
                "batch_id": row[0],
                "country": row[1],
                "event_type": row[2],
                "leg": row[3],
                "timestamp": row[4],
                "actor_id": row[5],
                "actor_type": row[6],
                "temperature": row[7],
                "humidity": row[8],
                "latitude": row[9],
                "longitude": row[10]
            }
            for row in rows
        ]
    }


@app.post("/api/predict")
async def predict_transaction(payload: dict):
    """
    Send a transaction to the Scala Spark model
    and return its fraud prediction.
    """
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "http://127.0.0.1:9000/predict",
                json=payload
            )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Scala model error: {response.text}"
            )

        return response.json()

    except httpx.RequestError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Could not connect to Scala model: {str(error)}"
        )
