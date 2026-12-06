from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from data_pipeline.transforms import to_model_input
from models.model.contracts import NUM_CLASSES

CLASS_NAMES = ("Fondo", "Sin daño", "Daño leve", "Daño grave", "Destruido")
PALETTE = np.asarray(
    [
        (0, 0, 0),
        (80, 180, 90),
        (255, 220, 0),
        (255, 130, 0),
        (220, 30, 30),
    ],
    dtype=np.uint8,
)


class NoiseModel(torch.nn.Module):
    """Modelo simulado para probar la interfaz sin cargar pesos."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch, _, _, height, width = images.shape
        return torch.randn(
            batch, NUM_CLASSES, height, width, device=images.device
        )


def predict_pair(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    model: torch.nn.Module,
    n: int = 256,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, dict[str, dict[str, float | int]]]:
    """Predice clases para un par RGB y devuelve overlay y área por clase."""
    if n < 32 or n & (n - 1):
        raise ValueError(f"N debe ser una potencia de 2 y >= 32; recibido {n}.")
    pre = _to_rgb_uint8(pre_image, "imagen previa")
    post = _to_rgb_uint8(post_image, "imagen posterior")
    pre = cv2.resize(pre, (n, n), interpolation=cv2.INTER_AREA)
    post = cv2.resize(post, (n, n), interpolation=cv2.INTER_AREA)
    images = to_model_input(pre, post).unsqueeze(0).to(device)

    model = model.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(images)
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (
        1,
        NUM_CLASSES,
        n,
        n,
    ):
        shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits)
        raise ValueError(
            f"El modelo debe devolver logits [1, {NUM_CLASSES}, {n}, {n}]; "
            f"se recibió {shape}."
        )
    if not torch.isfinite(logits).all().item():
        raise ValueError("El modelo devolvió logits no finitos.")

    mask = logits.argmax(dim=1)[0].cpu().numpy()
    overlay = post.copy()
    damaged = mask != 0
    overlay[damaged] = (
        0.55 * post[damaged].astype(np.float32)
        + 0.45 * PALETTE[mask[damaged]].astype(np.float32)
    ).astype(np.uint8)
    pixels = n * n
    areas = {
        CLASS_NAMES[class_id]: {
            "pixeles": int(np.count_nonzero(mask == class_id)),
            "porcentaje": float(np.count_nonzero(mask == class_id) * 100 / pixels),
        }
        for class_id in range(NUM_CLASSES)
    }
    return overlay, areas


def create_demo(
    model: torch.nn.Module | None = None,
    device: torch.device | str = "cpu",
) -> Any:
    """Crea la interfaz Gradio; acepta un modelo real o usa ruido para pruebas."""
    try:
        import gradio as gr
    except ImportError as error:
        raise ImportError(
            "Falta Gradio. Instálalo con `pip install gradio` para ejecutar la demo."
        ) from error

    inference_model = NoiseModel() if model is None else model
    sizes = [2**power for power in range(5, 11)]

    def run(
        pre_image: np.ndarray,
        post_image: np.ndarray,
        n: int,
    ) -> tuple[np.ndarray, dict[str, dict[str, float | int]]]:
        return predict_pair(pre_image, post_image, inference_model, int(n), device)

    with gr.Blocks(title="Evaluador de daños") as demo:
        gr.Markdown(
            "# Evaluación de daños por desastre\n"
            "Carga las imágenes antes y después del evento. "
            "El mapa muestra las clases predichas sobre la imagen posterior."
        )
        with gr.Row():
            pre = gr.Image(label="Antes", type="numpy")
            post = gr.Image(label="Después", type="numpy")
        n_input = gr.Dropdown(
            choices=sizes,
            value=256,
            label="N (tamaño cuadrado en píxeles)",
        )
        predict = gr.Button("Evaluar")
        result_image = gr.Image(label="Mapa de daños")
        area_summary = gr.JSON(label="Área por clase")
        predict.click(
            fn=run,
            inputs=[pre, post, n_input],
            outputs=[result_image, area_summary],
        )
        if model is None:
            gr.Markdown(
                "**Modo de prueba:** se muestran predicciones aleatorias; "
                "inicia la aplicación con `--checkpoint` para usar un modelo entrenado."
            )
    return demo


def _to_rgb_uint8(image: np.ndarray, name: str) -> np.ndarray:
    if image is None:
        raise ValueError(f"Debes proporcionar la {name}.")
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"La {name} debe ser RGB o RGBA [H, W, 3/4].")
    image = image[:, :, :3]
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError(f"La {name} contiene valores no finitos.")
        if image.size and image.max() <= 1:
            image = image * 255
    return np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Gradio de evaluación de daños.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()

    device = torch.device(args.device)
    model = None
    if args.checkpoint is not None:
        from evaluation_demo.evaluate import load_model

        model = load_model(args.checkpoint, device)
    demo = create_demo(model, device)
    demo.launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()
