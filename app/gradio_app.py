import gradio as gr
import numpy as np
from src.predict import predict_image, CLASSES

def infer(image_path):
    if image_path is None:
        return None, {}
    pred, mask = predict_image(image_path, "checkpoints/best_model.pt")
    total = pred.size
    stats = {CLASSES[i]: f"{(pred == i).sum() / total * 100:.2f}%" for i in range(4)}
    return mask, stats

demo = gr.Interface(
    fn=infer,
    inputs=gr.Image(type="filepath", label="Upload Mars Rover Image"),
    outputs=[gr.Image(label="Terrain Segmentation Mask"), gr.Label(label="Terrain Breakdown")],
    title="Mars Rover Terrain Segmentation",
    description="Semantic segmentation of Martian surface terrain (Soil, Bedrock, Sand, Big Rock)."
)

if __name__ == "__main__":
    demo.launch()
