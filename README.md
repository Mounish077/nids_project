\# Network Intrusion Detection System with Rigorous Dataset Validation



\## Project Overview



This project implements a Machine Learning-based Network Intrusion Detection System (NIDS) to identify malicious network activities from network traffic data.



The project focuses on preprocessing network traffic data, handling categorical and numerical features, training machine learning models, and evaluating their ability to classify different types of network attacks.



\## Objectives



\- Detect malicious network activities using machine learning.

\- Preprocess and transform network traffic features.

\- Compare the performance of different classification models.

\- Evaluate model performance using accuracy and weighted F1-score.

\- Analyze difficult attack classes and classification errors.

\- Generate visualizations to understand the dataset and model behavior.



\## Dataset



The project uses the \*\*NSL-KDD dataset\*\*, consisting of:



\- `KDDTrain+.txt` – Training dataset

\- `KDDTest+.txt` – Testing dataset



The dataset contains network traffic records representing normal activity and different categories of attacks.



The datasets are not included in this repository because of their size. They should be placed in the project directory before running the program.



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- Joblib



\## Machine Learning Models



Two classification models were evaluated:



1\. Random Forest

2\. Logistic Regression



\## Evaluation Results



\### Execution Results \& Summary



\- \*\*Training Samples:\*\* 125,973

\- \*\*Testing Samples:\*\* 22,544

\- \*\*Preprocessed Features:\*\* 122



| Model | Accuracy | Weighted F1-Score |

|---|---:|---:|

| Random Forest | 75.12% | 70.46% |

| Logistic Regression | 76.08% | 71.54% |



Logistic Regression achieved slightly higher accuracy and weighted F1-score than Random Forest on the evaluated test dataset.



\## Attack Class Analysis



The \*\*U2R (User to Root)\*\* and \*\*R2L (Remote to Local)\*\* attack classes were among the most difficult classes to detect.



This is mainly due to:



\- Severe class imbalance.

\- Very small numbers of samples compared with other attack classes.

\- Subtle characteristics that can resemble normal network activity.



This highlights the importance of evaluating intrusion detection systems beyond overall accuracy and considering class-level performance.



\## Generated Output Artifacts



The project generates the following outputs:



| File | Description |

|---|---|

| `summary.txt` | Evaluation results and analysis |

| `correlation\_heatmap.png` | Feature correlation visualization |

| `class\_distribution.png` | Distribution of network traffic classes |

| `feature\_importance.png` | Feature importance visualization |

| `confusion\_matrix.png` | Model classification performance |

| `nids\_model.pkl` | Trained model file |



\## Project Structure



```text

nids\_project/

│

├── nids\_project.py

├── requirements.txt

├── README.md

├── summary.txt

│

├── class\_distribution.png

├── correlation\_heatmap.png

├── feature\_importance.png

├── confusion\_matrix.png

│

├── KDDTrain+.txt

├── KDDTest+.txt

└── nids\_model.pkl

