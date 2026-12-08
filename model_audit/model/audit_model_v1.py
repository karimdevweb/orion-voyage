# %%
# ---------------------------------------------------------------
# audit_model_v1.py
# Audits the V1 model: checks its artefacts, reproduces the training,
# simulates a data incident and restores the reference state.
# Usage : python3 audit_model_v1.py audit|reproduce|incident|restore
#         [--input training_dataset.csv]
# ---------------------------------------------------------------
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------
# 1. Settings and shared tools
#    HERE is the folder of this script: the training is always run
#    from it, so outputs/ is always written in the same place.
# ---------------------------------------------------------------
HERE = Path(__file__).resolve().parent
TRAIN_SCRIPT = HERE / "train_linear_regression_v1_audit.py"
DEFAULT_INPUT = "training_dataset.csv"


def sha(path):
    """SHA-256 fingerprint of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_train(csv_file):
    """Run the training on a CSV and capture its messages and return code."""
    return subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT), str(csv_file)],
        cwd=HERE,
        capture_output=True,
        text=True,
    )

# %%
# ---------------------------------------------------------------
# 2. Audit
#    Reads the artefacts of the last training and checks 5 rules.
#    Each check is true or false. Exit code 0 if all are true, 2 otherwise.
# ---------------------------------------------------------------
def audit(input_file):
    model_path = HERE / "outputs" / "model.json"
    metrics_path = HERE / "outputs" / "metrics.json"

    if not model_path.exists() or not metrics_path.exists():
        sys.exit("ERREUR : lancez d'abord l'entrainement")

    model = json.loads(model_path.read_text())
    metrics = json.loads(metrics_path.read_text())

    checks = {
        # The results were produced from exactly this CSV
        "input_sha256_matches": metrics["sha256_input"] == sha(input_file),
        # The model declares its version
        "model_v1": model.get("version") == "v1",
        # The MAE is a number and not negative
        "valid_mae": isinstance(metrics.get("mae_v1"), (int, float))
                     and metrics["mae_v1"] >= 0,
        # A chronological split date is recorded
        "temporal_split": bool(metrics.get("split_date")),
        # The validation set is not empty
        "validation_rows": metrics.get("validation_rows", 0) >= 5,
    }

    print(json.dumps({
        "checks": checks,
        "metrics": metrics,
        "model_sha256": sha(model_path),
        "metrics_sha256": sha(metrics_path),
    }, indent=2))

    sys.exit(0 if all(checks.values()) else 2)

# %%
# ---------------------------------------------------------------
# 3. Reproducibility
#    Trains twice on the same CSV and compares the fingerprints of
#    the artefacts. Identical fingerprints = identical files.
# ---------------------------------------------------------------
def reproduce(input_file):
    first = run_train(input_file)
    if first.returncode != 0:
        sys.exit(first.stderr or first.stdout)
    model_1 = sha(HERE / "outputs" / "model.json")
    metrics_1 = sha(HERE / "outputs" / "metrics.json")

    second = run_train(input_file)
    if second.returncode != 0:
        sys.exit(second.stderr or second.stdout)
    model_2 = sha(HERE / "outputs" / "model.json")
    metrics_2 = sha(HERE / "outputs" / "metrics.json")

    result = {
        "same_model": model_1 == model_2,
        "same_metrics": metrics_1 == metrics_2,
        "model_sha256_run1": model_1,
        "model_sha256_run2": model_2,
        "metrics_sha256_run1": metrics_1,
        "metrics_sha256_run2": metrics_2,
    }
    print(json.dumps(result, indent=2))

    sys.exit(0 if result["same_model"] and result["same_metrics"] else 2)

# %%
# ---------------------------------------------------------------
# 4. Incident
#    Copies the CSV, puts -9 reservations on the first data row,
#    and runs the training on this copy. The training MUST refuse it.
#    The original CSV is never modified; the corrupted copy is kept
#    as evidence.
# ---------------------------------------------------------------
def incident(input_file):
    with open(input_file, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    rows[0]["reservations"] = "-9"

    incident_file = HERE / "incident_reservations_negative.csv"
    with open(incident_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = run_train(incident_file)
    print("Code retour de l'entrainement :", result.returncode)
    print((result.stdout + result.stderr).strip())
    print("Fichier incident :", incident_file.name)

    if result.returncode == 0:
        sys.exit("ERREUR : incident non detecte, l'entrainement a accepte le fichier")

    print("Incident correctement rejete. Ne pas entrainer sur ce CSV.")

# %%
# ---------------------------------------------------------------
# 5. Restore
#    Retrains on the reference CSV to bring outputs/ back to a sound
#    state. Returns the training's own exit code: 0 means restored.
# ---------------------------------------------------------------
def restore(input_file):
    result = run_train(input_file)
    print(result.stdout or result.stderr)
    sys.exit(result.returncode)

# %%
# ---------------------------------------------------------------
# 6. Entry point
#    Reads the action typed after the script name and runs the
#    matching function. --input chooses the CSV (default: the
#    training dataset).
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Audit of the V1 model")
    parser.add_argument("action", choices=["audit", "reproduce", "incident", "restore"])
    parser.add_argument("--input", default=DEFAULT_INPUT)
    args = parser.parse_args()

    input_file = HERE / args.input

    if args.action == "audit":
        audit(input_file)
    elif args.action == "reproduce":
        reproduce(input_file)
    elif args.action == "incident":
        incident(input_file)
    elif args.action == "restore":
        restore(input_file)


if __name__ == "__main__":
    main()


