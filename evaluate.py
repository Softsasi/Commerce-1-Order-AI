"""Smoke & schema evaluation script for Commerce-1-Order-AI."""

import json
import sys
from inference import predict

SAMPLE_PROMPT = 'Bhai 2ta chicken biryani ar 1ta borhani cart e add koro, delivery Dhanmondi.'
JSON_MODE = False


def main():
    output = predict(SAMPLE_PROMPT).strip()
    print("Output:", output)
    assert len(output) > 0, "Empty model output"
    assert "<think>" not in output, "Unexpected <think> tag in output"
    if JSON_MODE:
        parsed = json.loads(output)
        print("Valid JSON parsed:", type(parsed).__name__)
    print("PASS: Commerce-1-Order-AI evaluation succeeded.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
