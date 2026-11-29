"""Checks the workflow inputs before anything is downloaded."""

import os
import re
import sys

errors = []
if not re.fullmatch(r"[a-z0-9_]{1,40}", os.environ["MODEL_NAME"]):
    errors.append("model_name: use 1-40 lower-case letters, digits or _")
if not os.environ["PHRASE"].strip():
    errors.append("phrase is empty")
if not os.environ["WAKE_WORD"].strip():
    errors.append("wake_word is empty")
for name, low, high in (("SAMPLES", 50, 20000), ("TRAINING_STEPS", 100, 60000)):
    value = os.environ[name]
    if not value.isdigit() or not low <= int(value) <= high:
        errors.append(f"{name.lower()}: a whole number from {low} to {high}")
try:
    if float(os.environ["MAX_FAPH"]) <= 0:
        raise ValueError
except ValueError:
    errors.append("max_false_accepts_per_hour: a number above 0")

for e in errors:
    print(f"::error::{e}")
sys.exit(1 if errors else 0)
