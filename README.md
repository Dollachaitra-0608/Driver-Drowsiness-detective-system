# AI-Based Driver Drowsiness Detection System

## Project Overview

This project detects driver drowsiness using a Convolutional Neural Network (CNN) model and displays detection results through a Flask-based dashboard.

The system:

* Detects drowsiness from uploaded eye images
* Plays an alarm when drowsiness is detected
* Stores detection history
* Displays analytics in a progress dashboard

---

## Python Version Requirement

This project is tested and works with:

Python 3.10

Other Python versions may cause compatibility issues with:

* TensorFlow
* MediaPipe
* Pygame

Recommended version:

```
Python 3.10.x
```

---

## Features

* CNN-based drowsiness detection
* Alarm alert system
* Detection history logging
* Monthly analytics dashboard
* CSV report download
* Image upload detection interface

---

## Technologies Used

* Python 3.10
* Flask
* TensorFlow / Keras
* OpenCV
* MediaPipe
* Chart.js
* HTML / CSS / JavaScript
* ReportLab

---

## Installation

### Step 1 — Create virtual environment (Python 3.10)

Option 1:

```bash
python -m venv venv
```

Option 2 (recommended for this project):

```bash
python -m venv venv310
```

### Step 2 — Activate environment

Windows:

```bash
venv\Scripts\activate
```
or

```bash
venv310\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
python src/main.py
```

Open browser:

```
http://127.0.0.1:5000
```

