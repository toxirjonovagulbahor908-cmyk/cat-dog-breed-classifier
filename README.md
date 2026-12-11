# Cat & Dog Breed Classifier

Classification of 37 cat and dog breeds (Oxford-IIIT Pet) with three transfer learning approaches,
compared on the same data, plus a small browser demo.

Based on a course assignment (Najot Ta'lim, lesson 71). The experiments in the notebook were done by me.

Demo: https://mellifluous-strudel-4bdba4.netlify.app/

## Data

`timm/oxford-iiit-pet` from the Hugging Face Hub: 3,680 train and 3,669 test images, 37 classes
(12 cat and 25 dog breeds). 10% of train (368 images) is used as validation.

## Approaches

1. **CLIP zero-shot:** no training, the model picks the best text prompt for each image.
2. **ViT embeddings + Logistic Regression:** the ViT is frozen, a classical model is trained on top of its vectors.
3. **ViT fine-tuning:** the whole model is trained on the pet images (3 epochs, T4 GPU).

## Results

| Approach | Accuracy | Evaluated on |
|---|---|---|
| CLIP zero-shot, prompt "a photo of a {breed}, a type of pet." | 0.846 | 500 test images |
| CLIP zero-shot, breed name only | 0.784 | 500 test images |
| CLIP zero-shot, cat or dog only | 0.998 | 500 test images |
| ViT embeddings + Logistic Regression | 0.918 | 500 test images |
| ViT fine-tuning | 0.929 | validation set (368 images) |

The fine-tuned model was checked on the validation set, so it is not directly comparable
with the rows evaluated on the test subset.

Fine-tuning gave the best result. CLIP needs no training and is already strong for
cat vs dog, but the prompt wording changes the breed accuracy by about 6 points.

## Demo

`index.html` runs CLIP zero-shot (the first approach) in the browser with Transformers.js.
It uses the pretrained `Xenova/clip-vit-base-patch32`, so it does not include the fine-tuned model.
The model downloads on first use (about 150 MB) and is cached afterwards.

## Files

- `index.html`: demo page
- `notebooks/cat_dog_breed_classifier.ipynb`: experiments and results (Google Colab, GPU)

## Tools

Python, PyTorch, Hugging Face Transformers and Datasets, scikit-learn, Transformers.js
