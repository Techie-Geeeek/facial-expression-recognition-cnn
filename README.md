# Facial Expression Recognition using CNN

A deep learning project that classifies human facial expressions
into 7 emotions using a Convolutional Neural Network (CNN).

## Emotions Detected
Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

## Dataset
FER2013 - 35,887 grayscale face images (48x48 pixels),
each labelled with one of the 7 emotions.

## Tech Stack
- Python
- TensorFlow / Keras
- NumPy, Pandas
- Matplotlib

## Approach
- Loaded and preprocessed the FER2013 dataset
- Normalized pixel values and reshaped images to 48x48x1
- Built a CNN with convolution, pooling, and dropout layers
- Trained the model and evaluated it on the test set

## Result
Achieved around 38% validation accuracy. FER2013 is a difficult
dataset because many images are mislabelled and expressions
overlap, so this works as a baseline model.

## Future Improvements
- Data augmentation
- Transfer learning with a pretrained model
- Real-time detection using webcam and OpenCV
