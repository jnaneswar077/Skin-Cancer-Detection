# Skin Cancer Detection using Hybrid ANN-CNN Model

## Overview
This project aims to predict the presence of skin cancer using a hybrid deep learning model that integrates both tabular data and image data. The dataset used is the ISIC dataset, which contains skin lesion images along with associated metadata. The model achieves an accuracy of **88%** on the test set, demonstrating its effectiveness in combining multiple data modalities for improved prediction.

The hybrid model leverages:
1. **Tabular Data**: Metadata such as patient age, sex, lesion location, and other clinical features.
2. **Image Data**: RGB images of skin lesions resized to 128x128 pixels.

By combining these two data types, the model captures both visual patterns in the images and contextual information from the metadata, leading to robust predictions.

---

## Integration of Tabular and Image Data
The model integrates tabular and image data using a two-branch architecture:
1. **Image Data Pipeline**:
   - A pre-trained **EfficientNetB0** model is used as a feature extractor for the image data.
   - The backbone is frozen during initial training; optional fine-tuning can be performed later if desired.
   - The output of EfficientNet is flattened and passed through a dense layer for further processing.

2. **Tabular Data Pipeline**:
   - The tabular data is preprocessed using standardization (scaling to zero mean and unit variance).
   - A simple Artificial Neural Network (ANN) with dense layers processes the tabular data.

3. **Combined Model**:
   - The outputs of the image and tabular pipelines are concatenated.
   - The combined features are passed through additional dense layers to produce the final prediction.

---

## Architecture of the Model
The hybrid model consists of the following components:

### 1. **Image Branch**:
   - **Input**: 128x128x3 RGB images.
   - **Backbone**: Pre-trained EfficientNetB0 (frozen during initial training).
   - **Layers**:
     - EfficientNetB0 (feature extraction).
     - Flatten layer to convert 3D features to 1D.
     - Dense layer (128 units, ReLU activation).
     - Dropout layer (0.5 dropout rate for regularization).

### 2. **Tabular Branch**:
   - **Input**: Tabular data (12 features after preprocessing).
   - **Layers**:
     - Dense layer (64 units, ReLU activation).
     - Dropout layer (0.5 dropout rate for regularization).

### 3. **Combined Branch**:
   - **Concatenation**: The outputs of the image and tabular branches are concatenated.
   - **Layers**:
     - Dense layer (64 units, ReLU activation).
     - Dropout layer (0.5 dropout rate).
     - Output layer (1 unit, sigmoid activation for binary classification).

### 4. **Training**:
   - **Optimizer**: Adam optimizer with a learning rate of 0.001.
   - **Loss Function**: Binary cross-entropy (since it's a binary classification task).
   - **Metrics**: Accuracy.

---

## Results
The model achieves **88% accuracy** on the ISIC dataset, demonstrating its ability to effectively combine tabular and image data for skin cancer detection. The integration of metadata with image data provides additional context, improving the model's predictive performance.

---

## How to Use
1. **Set up your environment**
   - Ensure a recent Python 3 environment is available. A clean virtual environment is recommended.
   - Install all project dependencies using the list provided in the `requirements.txt` file.

2. **Obtain access to the dataset**
   - Create or use a Kaggle account to access the ISIC 2024 challenge data, adhering to the dataset license.
   - Place your Kaggle API token file (kaggle.json) where your system can access it. The data ingestion script expects it to be available so it can be copied to your Kaggle configuration directory if needed.

3. **Prepare the dataset locally**
   - Make the metadata file available at the path `Dataset/isic-2024-challenge/train-metadata.csv` under the project root.
   - Place all lesion image files within a directory named `Dataset/isic-2024-challenge/images/` under the project root. Each image filename should correspond to its ISIC identifier.
   - If your images are stored in a different location, configure your system’s environment so the variable named `ISIC_IMAGE_DIR` points to the directory that contains the images.

4. **Run the project end to end**
   - From the project root, execute the main entrypoint file named `main.py`.
   - The pipeline will perform the following steps automatically:
     - Load the metadata.
     - Address class imbalance by under-sampling the majority class prior to splitting.
     - Build training and testing datasets that combine image tensors and tabular features.
     - Construct the hybrid model architecture.
     - Train the model with early stopping and checkpointing of the best-performing weights.
     - Evaluate the trained model and report key classification metrics.

5. **Outputs and artifacts**
   - The best-performing model is saved under a `checkpoints` directory in the project root.
   - Console logs will summarize dataset sizes, training progress, and evaluation metrics (loss, accuracy, precision, recall, F1 score).

6. **Configuration tips**
   - If running on a system with a GPU, ensure your environment is configured for hardware acceleration to speed up training.
   - If EfficientNet weights cannot be fetched from the internet, ensure your machine has network access or pre-place the required files according to your deep learning framework’s cache conventions.

## Repository layout (high level)
- **notebooks/**: Exploratory work and experiments.
- **src/skin_cancer/**: Reusable modules for ingestion, imbalance handling, preprocessing, modeling, and evaluation.
- **main.py**: Entry point that ties together ingestion, preprocessing, training, and evaluation.
- **requirements.txt**: List of Python packages needed by this project.
- **LICENSE**: Project license.
- **README.md**: This documentation.

---

## Future Work
- Experiment with other pre-trained models (e.g., ResNet, Inception) for image feature extraction.
- Perform hyperparameter tuning to further improve accuracy.
- Explore additional data augmentation techniques for images.

---

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgments
- The ISIC dataset for providing high-quality skin lesion images and metadata.
- TensorFlow and Keras for providing the tools to build and train deep learning models.