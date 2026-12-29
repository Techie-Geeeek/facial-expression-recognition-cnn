# Facial Expression Recognition using CNN

A deep learning project that classifies human facial expressions
into 7 emotions using a Convolutional Neural Network (CNN)
trained on the FER2013 dataset.

## Emotions Detected
Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

## Dataset
FER2013 - 35,887 grayscale face images of size 48x48 pixels,
each labelled with one of the 7 emotions.

- Training set: 28,709 images
- Validation set (PublicTest): 3,589 images
- Test set (PrivateTest): 3,589 images

## Tech Stack
- Python
- TensorFlow / Keras
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn

## Approach
- Explored the dataset and checked class distribution
- Normalized pixel values and reshaped images to 48x48x1
- Applied data augmentation: rotation, width/height shift,
  zoom and horizontal flip
- Built a CNN with 3 convolutional blocks (256, 128 and 64 filters),
  each with Batch Normalization, ReLU and MaxPooling
- Added 3 dense layers (512, 256 and 128 units) with a
  softmax output layer for the 7 classes
- Trained with Adam optimizer (learning rate 0.001),
  batch size 64, up to 50 epochs
- Used EarlyStopping on validation loss to avoid overfitting
- Saved the trained model as model_64.h5

## Result
Achieved **66.84% accuracy** on the test set.
The model was also evaluated using a confusion matrix
and classification report.

## How to Run
1. Download the FER2013 dataset and place `fer2013.csv`
   in the project folder
2. Install the dependencies:
   `pip install tensorflow numpy pandas scikit-learn matplotlib seaborn opencv-python`
3. Run the script:
   `python main.py`

## Future Improvements
- Transfer learning with a pretrained model
- Real-time emotion detection using webcam and OpenCV
