Leaf images go in, one of 11 labels comes out: ten diseases and a healthy leaf. The pictures are the [tomato dataset](https://www.kaggle.com/datasets/oyebamijimicheal/tomato-dataset) published by Oyebamiji Micheal.

![One training image from each class](figures/dataset_examples.png)

Micheal already trained three convolutional networks on this set and wrote them up in [Tomato Disease Detection using Convolutional Neural Networks and Explainable AI](https://github.com/Oyebamiji-Micheal/Tomato-Disease-Detection-using-Convolutional-Neural-Networks-and-Explainable-AI): **VGG16**, **AlexNet**, and **ResNet-50**. On his test bar chart VGG16 was the strongest of the three, at about 88% accuracy, and he explained those predictions with LIME.

This repository starts from the same leaves and tries later architectures instead: **ConvNeXt**, **EfficientNet**, and **EfficientNetV2**.

## Result

EfficientNet-B0, with the convolutional body frozen and only the new 11-way layer trained, reaches 89.0% on the test set: 979 of 1100 images. The checkpoint is epoch 9, chosen by validation accuracy (90.0%). Rows below 80% are the two classes the model still confuses most often.

![EfficientNet-B0 test accuracy by class](figures/efficientnet_b0_test.png)

## Dataset

About 32,500 leaf photos, already split into folders. The folder name is the label.

| Split | Images |
|---|---:|
| `train` | 24,751 |
| `valid` | 6,683 |
| `test` | 1,100 |

Classes: Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Two-spotted spider mite, Target spot, Tomato yellow leaf curl virus, Tomato mosaic virus, healthy, and Powdery mildew.

`train` and `valid` are unbalanced. Late blight and healthy have the most training images (about 3,000 each). Powdery mildew has the fewest (904). `test` holds 100 images of every class.

Images are mostly 256×256 and 227×227 RGB. A few frames are larger or not square, and a handful of PNG files carry an alpha channel. The model input used here is RGB, resized to 224×224, then scaled with the ImageNet mean and standard deviation that the pretrained weights expect.

## Layout

```
data/                  local copy of train / valid / test (not in git)
import_dataset.ipynb   download the Kaggle archive and count images per class
explore_data.ipynb     class table, one sample frame, tensors for the network
```


