"""LAB 1 - E1: so sánh local[1] và local[2] trên cùng workload.

Mỗi phiên đo là một tiến trình Python/JVM riêng; thứ tự hai cấu hình được đảo
giữa các vòng. Lần chạy làm nóng không tính vào kết quả.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import psutil

from common import ROOT

ROWS = 40_000_000
PARTITIONS = 8
WARMUPS = 1
REPEATS = 3
ORDER = [1, 2, 2, 1]  # đảo thứ tự để giảm ảnh hưởng của nhiệt/tác vụ nền
MARK = 'E1_RESULT '


def worker(cores):
    from pyspark.sql import SparkSession, functions as F
    os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'
    os.environ['PYSPARK_PYTHON'] = sys.executable
    spark = (SparkSession.builder.appName(f'ADM-Lab1-E1-local{cores}')
             .master(f'local[{cores}]')
             .config('spark.sql.shuffle.partitions', '4')
             .config('spark.default.parallelism', '2')
             .config('spark.driver.memory', '2g')
             .config('spark.sql.session.timeZone', 'UTC')
             .getOrCreate())
    try:
        df = spark.range(0, ROWS, 1, PARTITIONS)
        query = (df.withColumn('group_id', F.col('id') % 100)
                 .withColumn('x', F.sin('id') * F.cos('id') + F.log1p('id'))
                 .groupBy('group_id')
                 .agg(F.count('*').alias('n'), F.sum('id').alias('s'), F.avg('x').alias('x')))

        def jvm():
            return [p for p in psutil.Process().children(recursive=True)
                    if 'java' in p.name().lower()]

        def cpu():
            return sum(sum(p.cpu_times()[:2]) for p in jvm())

        runs = []
        for i in range(WARMUPS + REPEATS):
            c0, t0 = cpu(), time.perf_counter()
            rows = query.collect()
            wall = time.perf_counter() - t0
            cpu_s = cpu() - c0
            assert len(rows) == 100 and sum(r['n'] for r in rows) == ROWS
            assert sum(r['s'] for r in rows) == ROWS * (ROWS - 1) // 2
            if i >= WARMUPS:
                runs.append({'wall_s': round(wall, 3), 'jvm_cpu_s': round(cpu_s, 3),
                             'jvm_rss_mb': round(sum(p.memory_info().rss for p in jvm()) / 2**20)})
        result = {'master': spark.sparkContext.master,
                  'partitions': df.rdd.getNumPartitions(), 'runs': runs}
        print(MARK + json.dumps(result), flush=True)
    finally:
        spark.stop()


def main():
    sessions = []
    for cores in ORDER:
        out = subprocess.run([sys.executable, __file__, '--cores', str(cores)],
                             stdout=subprocess.PIPE, text=True, check=True).stdout
        line = next(x for x in out.splitlines() if x.startswith(MARK))
        sessions.append(json.loads(line[len(MARK):]))
        print(sessions[-1], flush=True)

    summary = {}
    for master in ('local[1]', 'local[2]'):
        runs = [r for s in sessions if s['master'] == master for r in s['runs']]
        summary[master] = {'n_runs': len(runs)} | {
            f'median_{k}': round(statistics.median(r[k] for r in runs), 3) for k in runs[0]}
    speedup = summary['local[1]']['median_wall_s'] / summary['local[2]']['median_wall_s']
    result = {'rows': ROWS, 'warmups_per_session': WARMUPS, 'session_order': ORDER,
              'logical_cpus': psutil.cpu_count(), 'physical_cores': psutil.cpu_count(logical=False),
              'ram_gb': round(psutil.virtual_memory().total / 2**30, 1),
              'summary': summary, 'speedup': round(speedup, 3), 'sessions': sessions}
    out = ROOT / 'reports' / 'lab1_e1.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'summary': summary, 'speedup': result['speedup']}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cores', type=int)
    args = p.parse_args()
    worker(args.cores) if args.cores else main()
