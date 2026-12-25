# I-Powered Academic Text Classification

An experimental Natural Language Processing (NLP) application that classifies academic-workload text using a **Multinomial Naive Bayes** machine learning algorithm.
## 🚀 Live Demo

Try the deployed application here:

[Open Academic Text Classifier](https://academic-text-classifier-puviya.streamlit.app/)
## Features

- **Individual Text Analysis:** Classifies a single text input.
- **Batch Analysis:** Classifies multiple text entries using a CSV file.
- **Model Performance:** Displays evaluation metrics and a confusion matrix.
- **Unknown Word Handling:** Identifies inputs that do not contain recognized vocabulary.
- **Interactive Dashboard:** Built using Streamlit.

## Technologies Used

- Python
- Natural Language Processing (NLP)
- Multinomial Naive Bayes
- Streamlit
- Pandas
- JSON
- CSV

## Project Structure

```text
Stress_Detector/
│
├── app.py
├── train_model.py
├── evaluate_model.py
├── stress_dataset.csv
├── test_dataset.csv
├── stress_model.json
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone this repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder:

```bash
cd Stress_Detector
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train the model:

```bash
python train_model.py
```

5. Launch the application:

```bash
streamlit run app.py
```

## Model Information

The application uses Multinomial Naive Bayes to identify patterns in academic-workload text.

The training and testing datasets contain synthetic examples created for educational demonstration.

## Important Disclaimer

This application is an educational NLP demonstration. It identifies patterns in academic-workload text and is not a medical or psychological assessment. Its small synthetic dataset does not establish real-world accuracy or reliability.

## Author

AI & Data Science Undergraduate
