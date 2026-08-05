# Pure-NLP Document Toolkit

### Extractive Summarization • Mind Map Generation • Rule-Based Question Answering • Benchmark Evaluation

A Streamlit-based Natural Language Processing application that performs **document summarization, concept mapping, document question answering, and performance benchmarking** using **classical NLP algorithms**.

> **Built entirely without deep learning or pretrained language models**, demonstrating fundamental NLP concepts through **TF-IDF, TextRank, RAKE, cosine similarity, PageRank, and rule-based information extraction.**

---

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![NLP](https://img.shields.io/badge/NLP-Classical-success)
![License](https://img.shields.io/badge/License-MIT-green)

---

# Features

- Upload PDF, DOCX, TXT documents or paste raw text
- Generate extractive summaries using the TextRank algorithm
- Automatically build interactive mind maps using RAKE
- Ask natural language questions about uploaded documents
- Evaluate summarization performance using ROUGE metrics
- Evaluate question answering using Exact Match and Token F1
- Interactive Streamlit web application with real-time processing

---

# Technologies Used

- Python
- Streamlit
- Scikit-learn
- NLTK
- Pandas
- NumPy
- NetworkX
- PyVis
- TF-IDF
- RAKE
- PageRank
- Cosine Similarity
- Regular Expressions

---

# Project Workflow

```text
Upload Document / Paste Text
            │
            ▼
Text Extraction & Preprocessing
            │
            ▼
TF-IDF Feature Representation
            │
            ▼
 ┌──────────┼──────────┐
 │          │          │
 ▼          ▼          ▼
Summary   Mind Map   Question Answering
(TextRank) (RAKE)     (Rule-Based QA)
 │          │          │
 └──────────┼──────────┘
            ▼
      Streamlit Interface
            │
            ▼
   ROUGE / EM / F1 Evaluation
```

---

# Project Demonstration

## Home Page

![](images/home.png)

---

## Extractive Summarization

![](images/summary.png)

---

## Mind Map Generation

![](images/mindmap.png)

---

## Question Answering

![](images/qa.png)

---

## Summarization Benchmark

![](images/benchmark_summary.png)

---

## Question Answering Benchmark

![](images/benchmark_qa.png)

---

# Benchmark Results

## Summarization (CNN/DailyMail)

| Metric | Score |
|--------|------:|
| ROUGE-1 | 0.3183 |
| ROUGE-2 | 0.1268 |
| ROUGE-L | 0.2135 |

---

## Question Answering (SQuAD 2.0)

| Metric | Score |
|--------|------:|
| Exact Match | 26% |
| Token F1 Score | 33.78 |

---

# Project Structure

```text
nlp_project/
│
├── app.py
├── README.md
├── requirements.txt
├── images/
├── modules/
│   ├── file_reader.py
│   ├── preprocessing.py
│   ├── summarizer.py
│   ├── mindmap.py
│   └── qa.py
│
├── evaluation/
│   ├── evaluate_summarizer.py
│   ├── evaluate_qa.py
│   └── rouge_metric.py
│
├── data/
│   ├── sample.csv
│   └── squad_dev.xlsx
│
└── lib/
```

---

# Installation

```bash
git clone https://github.com/varshaadasaradhan/pure-nlp-toolkit.git

cd pure-nlp-toolkit

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt

streamlit run app.py
```

---

# Running the Application

Launch the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

---

# How It Works

## Extractive Summarization

- Sentence tokenization
- TF-IDF sentence vectorization
- Cosine similarity graph construction
- PageRank-based sentence ranking
- Top-ranked sentence extraction

---

## Mind Map Generation

- RAKE keyword extraction
- Concept relationship discovery
- Interactive graph construction
- Network visualization using PyVis

---

## Question Answering

- Question type detection
- TF-IDF sentence retrieval
- Rule-based answer extraction
- Confidence estimation
- Source sentence identification

---

## Evaluation

### Summarization

- ROUGE-1
- ROUGE-2
- ROUGE-L

### Question Answering

- Exact Match (EM)
- Token F1 Score

---

# Future Improvements

- Add abstractive summarization
- Hybrid retrieval-based question answering
- PDF annotation support
- Multi-document summarization
- Named Entity Recognition (NER)
- Knowledge Graph generation
- Additional benchmarking datasets

---

# Author

**Varshaa Dasaradhan**

B.Tech Computer Science & Engineering (Artificial Intelligence & Machine Learning)

SRM Institute of Science and Technology

**GitHub:** https://github.com/varshaadasaradhan

**LinkedIn:** https://linkedin.com/in/varshaadasaradhan

---

# License

This project is intended for **educational and research purposes**.