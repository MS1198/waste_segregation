 # ♻️ BinWise: AI Waste Sorting

A web app that classifies a photo of a waste item into 10 categories and tells you which bin it goes in. Built with a fine-tuned MobileNetV2 (transfer learning) and Streamlit.

**Live demo:** [(https://wastesegregation-dizvmymjkvzugxgwreyex3.streamlit.app/)]

## Features
- Upload an image or take a photo with the camera
- Predicts one of 10 classes, with the bin type, a disposal tip, and the top 3 predictions
- Grad-CAM heatmap showing which part of the image the model looked at
- Dashboard with session statistics, charts, and a CSV download of the history

## How it works
1. The image is resized to 224×224.
2. MobileNetV2, pretrained on ImageNet, extracts visual features.
3. A small classification head, trained on waste images, outputs probabilities for 10 classes.
4. The top class is shown with a disposal recommendation.

**Training:** transfer learning, then fine-tuning from layer 100 onward (learning rate 1e-5, up to 15 epochs with early stopping). Data augmentation: flip, rotation, zoom, and colour jitter. Dropout 0.2 and class weights for imbalance. 80/20 train/validation split.

## Dataset
Garbage Classification V2 (Kaggle, by sumn2u): battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash.

## Results (validation set, 2,451 images)

**Accuracy: 92% | Macro F1: 0.91**

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| battery | 0.95 | 0.95 | 0.95 | 139 |
| biological | 0.94 | 0.95 | 0.95 | 148 |
| cardboard | 0.95 | 0.88 | 0.91 | 266 |
| clothes | 0.99 | 0.99 | 0.99 | 365 |
| glass | 0.92 | 0.86 | 0.89 | 345 |
| metal | 0.80 | 0.95 | 0.87 | 209 |
| paper | 0.90 | 0.87 | 0.89 | 259 |
| plastic | 0.88 | 0.87 | 0.88 | 323 |
| shoes | 0.99 | 0.98 | 0.98 | 302 |
| trash | 0.71 | 0.83 | 0.76 | 95 |

The most common confusions are glass vs plastic and glass vs metal, which are often transparent or reflective, and cardboard vs paper. "Trash" is the weakest class because it is the smallest and the most varied.

## Limitations
- Accuracy was measured on images from the same dataset. Real-world photos with different lighting and backgrounds can score lower.
- The app classifies one item per image.
- Disposal tips are general; follow your local waste rules.

## Run locally
```bash
git clone https://github.com/https://github.com/MS1198/waste_segregation.git
cd YOUR-REPO
pip install -r requirements.txt
streamlit run app.py
```
Tested with Python 3.10.

## Project structure
```
app.py                  Streamlit app
waste.weights.h5        trained model weights
class_names.json        class labels
requirements.txt        dependencies
.streamlit/config.toml  theme
```