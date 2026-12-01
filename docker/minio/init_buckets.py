"""Crée les buckets MinIO nécessaires (mlflow, dvc) dès que le stockage répond."""

import time

import boto3

BUCKETS = ["mlflow", "dvc"]

s3 = boto3.client("s3", endpoint_url="http://minio:9000")

for attempt in range(1, 31):
    try:
        existing = {b["Name"] for b in s3.list_buckets()["Buckets"]}
        break
    except Exception as exc:
        print(f"Stockage pas encore prêt (tentative {attempt}/30) : {exc}")
        time.sleep(2)
else:
    raise SystemExit("Stockage injoignable après 30 tentatives")

for bucket in BUCKETS:
    if bucket not in existing:
        s3.create_bucket(Bucket=bucket)
    print(f"Bucket prêt : {bucket}")
