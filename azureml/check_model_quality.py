# ---------------------------------------------------------------
# check_model_quality.py
# Quality gate: reads the metrics.json of the training and refuses the
# model if it does not meet the rules. The workflow registers the
# model only if this script succeeds; otherwise it stops.
# Usage: python azureml/check_model_quality.py path/to/metrics.json
# ---------------------------------------------------------------
import sys
import json
import math

# Safety margin below the current V2 model (gain 50%, R2 0.76)
MIN_GAIN_VS_BASELINE = 0.30
MIN_R2 = 0.60

metrics = json.loads(open(sys.argv[1]).read())

values = [metrics["mae"], metrics["rmse"], metrics["r2"], metrics["mae_baseline_mean"]]
if not all(math.isfinite(v) for v in values):
    sys.exit("Quality gate failed: non-finite metric")

gain = 1 - metrics["mae"] / metrics["mae_baseline_mean"]
print(f"MAE {metrics['mae']} | baseline {metrics['mae_baseline_mean']} | gain {gain:.1%} | R2 {metrics['r2']}")

if gain < MIN_GAIN_VS_BASELINE:
    sys.exit(f"Quality gate failed: gain {gain:.1%} below {MIN_GAIN_VS_BASELINE:.0%}")
if metrics["r2"] < MIN_R2:
    sys.exit(f"Quality gate failed: R2 {metrics['r2']} below {MIN_R2}")

print("Quality gate passed")