# SMS Spam Detection Using Deep Learning

## Project Overview
This project implements a deep learning-based SMS Spam Classifier using PyTorch and Natural Language Processing (NLP). It classifies SMS messages into two categories: Ham (legitimate messages) and Spam (unwanted messages).

## Dataset
- **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- Total original messages: 5,572
- Messages after duplicate removal: 5,169
- Ham messages: 4,516
- Spam messages: 653

## Technologies Used
- Python
- PyTorch
- Pandas and NumPy
- Scikit-learn
- NLTK
- Matplotlib and Seaborn
- TF-IDF Vectorization

## Project Workflow
1. Dataset loading and exploration
2. Duplicate removal and data cleaning
3. Label encoding
4. Training and testing data splitting
5. Text vectorization using TF-IDF
6. Conversion into PyTorch tensors
7. Neural network model development
8. Model training and validation
9. Performance evaluation
10. Sample message prediction

## Model Architecture
- Input Layer: 5,000 features
- Hidden Layer 1: 256 neurons
- Hidden Layer 2: 128 neurons
- Output Layer: 1 neuron
- Activation Function: ReLU
- Dropout: 0.4 and 0.3
- Loss Function: BCEWithLogitsLoss
- Optimizer: Adam
- Learning Rate: 0.001
- Early Stopping: Patience of 5 epochs

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.87% |
| Precision | 89.78% |
| Recall | 93.89% |
| F1-Score | 91.79% |
| ROC-AUC | 99.50% |

### Confusion Matrix
- True Negatives: 889
- False Positives: 14
- False Negatives: 8
- True Positives: 123

## Saved Model Files
- `spam_classifier.pth` – Trained PyTorch model weights.
- `tfidf_vectorizer.joblib` – Saved TF-IDF vectorizer.

## How to Run
1. Clone this repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Deep_Learning_NLP.ipynb` in Jupyter Notebook or VS Code.
4. Run the notebook cells sequentially.

## Sample Predictions

| SMS Message | Prediction |
|---|---|
| Congratulations! You have won a free iPhone. Claim now! | Spam |
| Hey, are we still meeting tomorrow? | Ham |
| URGENT! You have won a cash prize. Call now! | Spam |
| Can you send me the assignment notes? | Ham |

## Limitations
- The model is trained on the UCI SMS Spam Collection dataset.
- Predictions on unfamiliar or differently worded messages may be less reliable.
- Confidence scores are model outputs and are not guaranteed to represent calibrated probabilities.

## Author
Developed as part of a Deep Learning and NLP internship task.