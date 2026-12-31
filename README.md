\# Plant Disease Detection from Leaf Images



A Streamlit app that identifies plant diseases from a photo of a leaf.



\## Features

\- 38 classes of healthy and diseased leaves

\- Rejects non-leaf images using CLIP

\- Shows the top 3 predictions with confidence

\- Gives no diagnosis when confidence is below 70%



\## Results (8,146 test images)

| Metric | Score |

|---|---|

| Accuracy | 97.5% |

| Macro F1-score | 0.965 |



\## Method

\- Dataset: \[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), colour images (54,305)

\- Split: 70% train, 15% validation, 15% test

\- Model: MobileNetV2 (transfer learning, then fine-tuning the last 30 layers)

\- Images resized to 224x224 and scaled to -1 to 1



\## Run locally (Windows, Python 3.13)

```

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

streamlit run app.py

```

The first run downloads the CLIP model.



\## Limitations

\- Most training photos have plain backgrounds, so real field photos are less accurate.

\- Unsupported plants can be misclassified.

\- A random split may place photos of the same leaf in both train and test sets, so the scores may be optimistic.

\- This is a student prototype, not a substitute for expert advice.

\-Discord-style interface with scan history for the current session

