from pathlib import Path
import os
from huggingface_hub import hf_hub_download

#local

ARTIFACT_DIR = Path("./artifacts")

TFLITE_FILE = ARTIFACT_DIR / "pharmacheck_resnet50v2.tflite"
KERAS_FILE = ARTIFACT_DIR / "pharmacheck_resnet50v2.keras"


def ensure_models_exist():
    """
    Download models if they are not available locally.
    """

    ARTIFACT_DIR.mkdir(exist_ok=True)

    if not TFLITE_FILE.exists():
        print("Downloading TFLite model...")

        hf_hub_download(
            repo_id="Hortance/pharmacheck-models",
            filename="pharmacheck_resnet50v2.tflite",
            local_dir=str(ARTIFACT_DIR),
        )

    if not KERAS_FILE.exists():
        print("Downloading Keras model...")

        hf_hub_download(
            repo_id="Hortance/pharmacheck-models",
            filename="pharmacheck_resnet50v2.keras",
            local_dir=str(ARTIFACT_DIR),
        )

    print("Models ready.")