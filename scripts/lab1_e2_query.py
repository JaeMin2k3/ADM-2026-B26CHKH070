"""LAB 1 - E2: nhu cầu thuê trung bình theo giờ vào ngày làm việc, thời tiết mức 1.

Kết quả Spark được đối chiếu với phép tính độc lập bằng thư viện csv của Python.
"""
import csv
import json
from collections import defaultdict

from pyspark.sql import functions as F

from common import ROOT, ensure_dirs, spark_session

ensure_dirs()
SRC = ROOT / 'data/raw/hour.csv'

spark = spark_session('ADM-Lab1-E2')
try:
    df = spark.read.csv(str(SRC), header=True, inferSchema=True)
    query = (df.filter((F.col('workingday') == 1) & (F.col('weathersit') == 1))
             .groupBy('hr')
             .agg(F.count('*').alias('n_hours'), F.avg('cnt').alias('avg_cnt'),
                  F.max('cnt').alias('max_cnt'))
             .orderBy(F.desc('avg_cnt'), 'hr'))
    query.show(24)
    rows = [r.asDict() for r in query.collect()]
finally:
    spark.stop()

# Kiểm chứng độc lập: không dùng Spark, đối chiếu cả 24 giờ.
groups = defaultdict(list)
with SRC.open(encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        if r['workingday'] == '1' and r['weathersit'] == '1':
            groups[int(r['hr'])].append(int(r['cnt']))
assert len(rows) == len(groups) == 24
for r in rows:
    v = groups[r['hr']]
    assert r['n_hours'] == len(v) and r['max_cnt'] == max(v)
    assert abs(r['avg_cnt'] - sum(v) / len(v)) < 1e-9
for r in (rows[0], rows[-1]):
    v = groups[r['hr']]
    print(f"hr={r['hr']}: Spark={r['avg_cnt']:.4f}; Python={sum(v)}/{len(v)}={sum(v) / len(v):.4f}")
print('Independent check: 24/24 hours match')

out = ROOT / 'reports' / 'lab1_e2.json'
out.write_text(json.dumps({'filter': 'workingday=1 AND weathersit=1', 'rows': rows}, indent=2),
               encoding='utf-8')
