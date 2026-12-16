"""Export AccelWattch per-kernel power to CSV (one row per kernel launch).

Usage: python3 export_kernel_power.py [accelwattch_power_report.log] [output.csv]
"""
import csv
import sys
from pathlib import Path

report = Path(sys.argv[1] if len(sys.argv) > 1 else 'accelwattch_power_report.log')
out = Path(sys.argv[2] if len(sys.argv) > 2 else 'kernel_power_uncalibrated.csv')

rows = []
row = None
for line in report.read_text().splitlines():
    if '=' not in line:
        continue
    key, value = (part.strip() for part in line.split('=', 1))
    key = key.rstrip(',').strip()
    if key == 'kernel_name':
        row = {}
        rows.append(row)
    if row is not None and (key in ('kernel_name', 'kernel_launch_uid', 'kernel_avg_power')
                            or key.startswith('gpu_avg_')):
        row[key] = value

if not rows:
    sys.exit(f'No kernel reports found in {report}')

fields = list(dict.fromkeys(key for row in rows for key in row))
with out.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f'Wrote {out}: {len(rows)} kernel launches')
