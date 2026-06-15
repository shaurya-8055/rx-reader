# rx-reader

Reads a photo of a handwritten Indian prescription and returns each medicine
line as strict JSON: drug, strength, form, dose pattern, duration and
instructions. Each line is matched to a pharmacy catalog and checked by
deterministic safety rules. Anything uncertain goes to a pharmacist; nothing
is ordered automatically.

Demo only, not medical advice.

Author: Shaurya Shakya.

## Run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

    uv sync
    uv run pytest

More instructions are added as the project grows.
