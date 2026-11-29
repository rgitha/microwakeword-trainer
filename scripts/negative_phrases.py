"""Prints the negative phrases one per line (input separated by ;)."""

import os

phrases = [p.strip() for p in os.environ.get("NEGATIVE_PHRASES", "").split(";") if p.strip()]
if not phrases:
    phrases = ["okay", "hello"]
print("\n".join(phrases))
