from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SAMPLES = ROOT / "data" / "samples"
CLASS_NAMES = ("Без целевых патологий", "Пневмония · Non-COVID", "COVID-19")
CLASS_CODES = ("Normal", "Non-COVID", "COVID-19")

# checkpoint_248.pt predicts Normal, COVID-19, Non-COVID, in this order.
# Public IDs and the order used for JSON, colours and lesion gating stay fixed.
OUTPUT_TO_CLASS = (0, 2, 1)
COVID_CLASS = 2
