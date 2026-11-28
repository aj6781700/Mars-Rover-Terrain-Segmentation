# Mars Rover Terrain Segmentation

Semantic segmentation of Martian surface terrain (`soil`, `bedrock`, `sand`, `big rock`) using U-Net and DeepLabV3+ architectures.

## Repository Structure
- `notebooks/`: Step-by-step EDA, preprocessing, training, and evaluation notebooks.
- `src/`: Modular PyTorch dataset, model architectures, evaluation metrics, and inference scripts.
- `app/`: Gradio web interface for interactive terrain prediction.
- `results/`: Evaluation metrics (`metrics.csv`) and confusion matrices.

## Setup & Usage
```bash
pip install -r requirements.txt
python app/gradio_app.py
```
