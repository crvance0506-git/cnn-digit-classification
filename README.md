# Deep Learning Digit Recognition with CNN

## Description
This project is a Python application that uses a **Convolutional Neural Network** trained on the **MNIST dataset** to recognize handwritten digits. Users can **draw a digit in a GUI window** using **pygame**, and the trained model predicts the digit in real-time.  

---

## Setup Instructions

1. **Clone the repository:**

```
git clone https://github.com/crvance0506-git/cnn-digit-classification
cd cnn-digit-classification
```

2. **Create a virtual environment (optional, recommended):**

```
python -m venv venv

# macOS/Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

3. **Install required packages:**

```
pip install -r requirements.txt
```

4. **Download the trained model weights:**
- Navigate to this [Kaggle](https://www.kaggle.com/code/cvance0515/digit-classicifcation-ipynb/notebook) link
- Enter *Output*, then download the .pth file
- Place the .pth file into the root directory of the project

5. **Run the application:**

```
python digits.py
```

## How to Use

- For the best results, draw the numbers large, as the resizing of the image causes issues with smaller drawn numbers when input into the model
- Press "C" to clear the drawing to draw again
- Closing the GUI window stops the application
