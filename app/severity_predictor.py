import joblib
import pandas as pd

from app.corpus import ROOT_DIR


MODEL_PATH = ROOT_DIR / "models" / "severity_pipeline_v3.joblib"


class SeverityPredictor:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

    def predict(self, title, component="", product="", version=""):
        data = pd.DataFrame(
            [
                {
                    "short_desc": title,
                    "component": component.strip().lower() or "unknown",
                    "product": product.strip().lower() or "unknown",
                    "version": version.strip().lower() or "unknown",
                }
            ]
        )
        return str(self.model.predict(data)[0])
