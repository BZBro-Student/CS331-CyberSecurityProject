# TFLOP
A Machine Learning based spam/phishing detector built with TensorFlow, Keras, and Scikit. UI served via a Tornado webserver.

Dependencies:

tensorflow
keras
numpy
pandas
scikit-learn
kagglehub
python-dotenv
tornado

# Setup
## 1. Install Dependencies:
```bash
pip install -r requirements.txt
```
## 2. Configure .env
```bash
KAGGLE_API_TOKEN=
DATASETURL=naserabdullahalam/phishing-email-dataset
```
# Usage
## Train
```bash
python -m src.train
```
## Start Server
```bash
cd TFLOP
python -m src.server.server
```