"""
run_all.py — Run all time-series analyses
==========================================
Author: Yasir Aziz
"""
import subprocess, sys

scripts = [
    "data/generate_data.py",
    "stocks/stock_analysis.py",
    "crypto/crypto_analysis.py",
    "weather/weather_analysis.py",
]

for script in scripts:
    print(f"\n{'='*55}")
    print(f"  Running: {script}")
    print('='*55)
    result = subprocess.run([sys.executable, script], check=False)
    if result.returncode != 0:
        print(f"  [WARN] {script} exited with code {result.returncode}")

print("\n✅ All analyses complete! Check the results/ folder.")
