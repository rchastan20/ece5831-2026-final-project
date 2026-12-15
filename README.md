# ECE-5831 2026 Final Project - Traffic Sign Classification with a Convolutional Neural Network

- A lightweight convolutional neural network (CNN), built with TensorFlow/Keras, that classifies the 43 traffic sign classes of the German Traffic Sign Recognition Benchmark (GTSRB). 
- The project compares eight model configurations, evaluates the final model once on the official GTSRB test set, and tests it on digital images of U.S. traffic signs.

**Author:** Raymond Chastang

## File List
- `final-project.ipynb`
- `README.md`
- `us_traffic_signs/`
- `gtsrb_data/` (external location)

## Content Within File "final-project.ipynb"
- Load of GTSRB and US traffic sign image data
- Explore GTSRB class balance
- Examine GTSRB image sizes and distribution throughout dataset
- Show one sign example per class of GTSRB dataset
- Split 85/15 by Track and Normalize Images
- Build baseline model with default configuration
- Build final model with light augmentation
- Show metrics comparing baseline and final model on performance of training/validation set
- Show metrics comparing baseline and final model on performance of test set
- Show per class detailed report of final model test set
- Load US traffic sign images and resize
- Test US traffic sign classification against final model
- Show US traffic sign classification metrics

## Content Within Folder "gtsrb_data/"
- Official GTSRB Training and Test Dataset
- Download GTSRB from Google Drive: https://drive.google.com/file/d/1nKGlu6RSF4LJ0lK2RR7s1153yj40myGb/view?usp=sharing
- Extract a folder from `gtsrb_data.zip` named `gtsrb_data/`
- Place this folder into the same location as `final-project.ipynb`

## Content Within Folder "us_traffic_signs/"
- 23 different digital US traffic sign images
- Place this folder in same location as `final-project.ipynb`
- Also available from Google Drive: https://drive.google.com/drive/folders/1gBTHrqJZi2vgAbBhug18vuWU0jF3nk0I?usp=sharing

## Project Report and Presentation Download
- Report via Google Drive: https://drive.google.com/file/d/1hckF6HXtbga_ZfJHJ8ccrQtUvlzPa1WO/view?usp=sharing
- Presentation via Google Drive: https://docs.google.com/presentation/d/1cYabcLcOcTd1vc_jr_vHv8W3sRH6-OnE/edit?usp=sharing&ouid=110348539648721635286&rtpof=true&sd=true

## Results

| Model | Validation accuracy | Test accuracy | Test macro F1 | Test loss |
|---|---|---|---|---|
| Baseline Model | 96.97% | 95.18% | 0.921 | 0.339 |
| **Final Model (Light Augmentation)** | **97.54%** | **95.58%** | **0.931** | **0.218** |

Key findings:

- Light data augmentation (small shifts, zoom and contrast changes, and no rotation) was the only change that clearly improved the model.
- The model is strongest on signs with a unique shape or color and weakest on red triangle warning signs that differ only by a small icon.
- Very dark images cause failures. The Curve left class scored 0% on validation because its only validation track was nearly black, but 80% on the test set.
- On U.S. signs, 3 of the 7 signs with a German equivalent were classified correctly (Stop, Do Not Enter, No Trucks).

## Requirements
- Python 3.10 or later
- TensorFlow (includes Keras), NumPy, pandas, Pillow, matplotlib, scikit-learn
- A GPU is not required. Training runs on a CPU at about 2 seconds per epoch.

Install the packages:
```
pip install tensorflow numpy pandas pillow matplotlib scikit-learn
```

## How to Run

Run the notebook cells in order:

1. **Exploration:** loads `Train.csv` and `Test.csv` and plots class balance, image sizes, one sample per class and the number of tracks per class.
2. **Preprocessing:** crops each image to its bounding box, resizes it to 32×32 and normalizes pixel values to 0–1.
3. **Train/validation split:** splits the official training set 85/15 **by track**, organized by class.
4. **Model building and training:** builds the CNNs with the Keras API and trains it.
5. **Evaluation:** prints accuracy, loss, macro F1, a per-class classification report and the most frequently confused class pairs.
6. **Test set:** evaluates the baseline and final models once on the official test set.
7. **U.S. sign test:** loads the images in `us_traffic_signs/`, pads each to a square on a white background, resizes it to 32×32, and shows the model's predictions.

- The **final model** adds light augmentation layer after input layern
- Random translation and zoom of up to 5% and random contrast (factor 0.2). 
- Horizontal flips are not used because they change a sign's meaning (for example, Curve left becomes Curve right).

## Configurations Tested

- All configurations were compared on the same validation set. The test set was not used for model selection.
- Only the baseline and the chosen light data augmentation model are included in the notebook.
- Use below table for configurations on other tested models.

| Configuration | Epochs |
|---|---|
| Baseline | 10 |
| Baseline + Dense(128) hidden layer | 10 |
| Baseline | 30 | 
| Original Augmentation (with rotation) | 10 |
| Original Augmentation (with rotation) | 30 |
| Baseline, 48×48 input | 10 |
| **Light Augmentation (Final)** | **10** |
| Light Augmentation | 30 |

## Notes

- **Track-based split:** GTSRB training images come in tracks of about 30 near-identical frames of one physical sign. Splitting by track keeps near-duplicate frames from appearing in both training and validation, which would inflate validation accuracy.
- **Reproducibility:** a fixed random seed (42) is used for the data split and for training.

## Data Source

GTSRB was created by the Institute for Neural Computation at Ruhr University Bochum
