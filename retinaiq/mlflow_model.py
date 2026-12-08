"""MLflow flavor for versioned, preprocessed tensor inference."""
import mlflow.pyfunc
import numpy as np
import torch

from retinaiq.models import load_model


class TensorModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model, self.checkpoint = load_model(context.artifacts["checkpoint"])

    def predict(self, context, model_input, params=None):
        pixels = torch.from_numpy(np.ascontiguousarray(model_input["image"]))
        clinical = torch.from_numpy(np.ascontiguousarray(model_input["clinical"]))
        with torch.inference_mode():
            return (self.model(pixels, clinical) / self.checkpoint["temperature"]).softmax(1).numpy()
