# Alzheimer's Detection from MRI: ADD-Net (CNN) vs YOLOv8

Classifies brain MRI slices into four stages of Alzheimer's disease (non-demented, very mild, mild, moderate) with two approaches, and compares them:

1. **ADD-Net**, a lightweight CNN built for small, imbalanced MRI datasets, **reproduced from the published paper** (credit below), with real-case testing and a web GUI added.
2. **YOLOv8n-cls**, Ultralytics' classification model, trained on the same dataset for comparison.

![Gradio demo](images/gui_demo.gif)

## Results

| Model | Test accuracy | Notes |
|---|---|---|
| ADD-Net (SMOTETomek-balanced data) | **≈ 98.8%** | F1 ≈ 98.8%, precision ≈ 98.9% on the held-out test split |
| YOLOv8n-cls (20 epochs) | ≈ 68.6% top-1 | Trained briefly; would likely improve with longer training and augmentation |

![YOLO results](images/yolo_results.png)

ADD-Net's lead comes mainly from class balancing and a design suited to small 2-D MRI datasets. YOLO is built for detection on natural images and needs much more training to compete here.

## Notebooks

| Notebook | What it does |
|---|---|
| [`ADDNet.ipynb`](ADDNet.ipynb) | Downloads the dataset from Kaggle → loads and rescales images → balances classes with SMOTETomek → trains ADD-Net with LR-reduction callbacks → accuracy, F1, precision, recall, AUC, confusion matrix, ROC → tests on new images → **Gradio web app** for uploading an MRI and getting a prediction |
| [`YOLOAlzheimers.ipynb`](YOLOAlzheimers.ipynb) | Trains YOLOv8n-cls on the same four classes, plots training curves, runs inference, Gradio demo |

Both run on Google Colab. For the Kaggle download, create your **own** API token (Kaggle → Settings → *Create New Token*) and upload `kaggle.json` when the notebook asks. **Never commit `kaggle.json` to Git.**

## Dataset

[Alzheimer MRI dataset on Kaggle](https://www.kaggle.com/datasets/shahidzikria/alz-dataset): 4 classes, heavily imbalanced, which is why SMOTETomek oversampling is applied before training.

## Credit

ADD-Net was proposed by **M. M. S. Fareed, S. Zikria, G. Ahmed, et al.**, *"ADD-Net: An Effective Deep Learning Model for Early Detection of Alzheimer Disease in MRI Scans,"* IEEE Access, vol. 10, pp. 96930–96951, 2022. [doi:10.1109/ACCESS.2022.3204395](https://doi.org/10.1109/ACCESS.2022.3204395). The authors' reference implementation is at [github.com/shahidzikria/ADD-Net](https://github.com/shahidzikria/ADD-Net). This repository reproduces their model; the real-case testing, the Gradio interface and the YOLOv8 comparison were added here.

**Tools:** Python, TensorFlow/Keras, imbalanced-learn, Ultralytics YOLOv8, Gradio, Google Colab
