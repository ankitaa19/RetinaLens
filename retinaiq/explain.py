"""Image-aligned Grad-CAM and conditional perturbation explainers."""
import base64
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image

from retinaiq.images import normalize, prepare
from retinaiq.models import transform_clinical


def preview(rgb):
    image = Image.fromarray(rgb)
    image.thumbnail((720, 720))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=87)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def predictor(model, checkpoint):
    device = next(model.parameters()).device

    def predict(pixels, clinical):
        images = torch.from_numpy(np.stack([normalize(image) for image in pixels])).to(device)
        features = torch.from_numpy(transform_clinical(clinical, checkpoint["scaler"])).to(device)
        with torch.inference_mode():
            return (model(images, features) / checkpoint["temperature"]).softmax(1).cpu().numpy()
    return predict


def gradcam_layer(model):
    """The final convolutional feature block shared by every RetinaNet backbone."""
    layer = model.encoder[-1]
    if not isinstance(layer, torch.nn.Module):
        raise ValueError("The configured model has no Grad-CAM-compatible feature block")
    return layer


def explain(model, checkpoint, rgb, values, target=None, method="gradcam", seed=41, opacity=.55):
    config = checkpoint["config"]
    pixels, box = prepare(rgb, config["size"], config["enhanced"])
    predict = predictor(model, checkpoint)
    if target is None:
        target = int(predict([pixels], [values])[0].argmax())
    if not 0 <= target < 5:
        raise ValueError("Explanation class must be between 0 and 4")
    result = {"method": method, "class": target}
    if method == "gradcam":
        if not 0 <= opacity <= 1:
            raise ValueError("Grad-CAM overlay opacity must be between 0 and 1")
        device = next(model.parameters()).device
        image = torch.from_numpy(normalize(pixels))[None].to(device).requires_grad_()
        features = torch.from_numpy(transform_clinical([values], checkpoint["scaler"])).to(device)
        captured = {}

        def capture_activation(_module, _inputs, output):
            captured["activation"] = output

        def capture_gradient(_module, _grad_input, grad_output):
            captured["gradient"] = grad_output[0]

        layer = gradcam_layer(model)
        forward = layer.register_forward_hook(capture_activation)
        backward = layer.register_full_backward_hook(capture_gradient)
        try:
            model.zero_grad(set_to_none=True)
            scores = model(image, features)
            scores[0, target].backward()
            activations, gradient = captured.get("activation"), captured.get("gradient")
        finally:
            forward.remove()
            backward.remove()
        if activations is None or gradient is None or not torch.isfinite(activations).all() or not torch.isfinite(gradient).all():
            raise ValueError("Grad-CAM gradients were unavailable or non-finite")
        cam = (activations * gradient.mean((2, 3), keepdim=True)).sum(1).relu()[0].detach().float().cpu().numpy()
        if not np.isfinite(cam).all():
            raise ValueError("Grad-CAM produced a non-finite heatmap")
        empty_heatmap = float(cam.max()) <= 0
        if empty_heatmap:
            # A uniform map is not evidence of attention. Do not render it as an overlay.
            result.update(original=preview(rgb), attention_status="unavailable_empty",
                          attention_unavailable_reason="The selected model output had no positive Grad-CAM activation.")
            return result
        cam /= float(cam.max())
        x1, y1, x2, y2 = box
        heat = cv2.resize(cam, (x2-x1, y2-y1))
        color = cv2.applyColorMap(np.uint8(255*heat), cv2.COLORMAP_TURBO)[:, :, ::-1]
        overlay = rgb.copy()
        alpha = opacity * heat[:, :, None]
        overlay[y1:y2, x1:x2] = (overlay[y1:y2, x1:x2]*(1-alpha) + color*alpha).astype(np.uint8)
        border = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY) <= 12
        heatmap = cv2.applyColorMap(np.uint8(255*heat), cv2.COLORMAP_TURBO)[:, :, ::-1]
        result.update(original=preview(rgb), heatmap=preview(heatmap), overlay=preview(overlay), opacity=opacity,
                      attention_status="available",
                      dark_region_activation=float(heat[border].sum() / max(heat.sum(), 1e-8)))
    elif method in {"shap", "lime-clinical"}:
        if model.clinical is None:
            raise ValueError("This model has no clinical branch")
        background = np.asarray(checkpoint["background"])

        def conditional(rows):
            return predict([pixels] * len(rows), rows)

        sample = np.asarray(values, dtype=float)
        sample = np.where(np.isnan(sample), checkpoint["scaler"]["median"], sample)
        if method == "shap":
            import shap
            def selected(rows):
                return conditional(rows)[:, target]

            attribution = shap.Explainer(selected, shap.maskers.Independent(background),
                                        algorithm="exact", feature_names=["Age", "HbA1c"])(sample[None])
            result.update(base_value=float(attribution.base_values[0]),
                          contributions=dict(zip(["Age", "HbA1c"], attribution.values[0].tolist())))
        else:
            from lime.lime_tabular import LimeTabularExplainer
            explainer = LimeTabularExplainer(background, feature_names=["Age", "HbA1c"], random_state=seed)
            fit = explainer.explain_instance(sample, conditional, labels=(target,), num_samples=400)
            result.update(contributions=dict(fit.as_list(label=target)), local_r2=float(fit.score))
    elif method == "lime":
        from lime.lime_image import LimeImageExplainer
        from skimage.segmentation import mark_boundaries, slic

        def classify(images):
            return np.concatenate([predict(chunk, [values] * len(chunk))
                                   for chunk in np.array_split(images, max(1, (len(images)+15)//16))])

        fit = LimeImageExplainer(random_state=seed).explain_instance(
            pixels, classify, labels=(target,), top_labels=None, num_samples=192,
            batch_size=16, random_seed=seed, segmentation_fn=lambda image: slic(
                image, n_segments=48, compactness=12, start_label=0))
        image, mask = fit.get_image_and_mask(target, positive_only=False, num_features=8)
        result.update(original=preview(rgb), explanation=preview(np.uint8(mark_boundaries(image, mask)*255)),
                      local_r2=float(fit.score))
    else:
        raise ValueError("Unknown explanation method")
    return result
