# CIRThan
A Sketch+Text Composed Image Retrieval Dataset for Thangka

## Publication

## Motivation

## Dataset overview
<p align="center">
  <img src="dataset_statistics.png" width="600" />
</p>

The table summarizes the key statistics of the proposed dataset.
The dataset consists of 2,287 high-quality thangka images, each paired with one human-drawn sketch and a set of three hierarchical textual descriptions.
Following standard train–test split, we randomly assign 80\% of the data for training, and 10\% for test, comprising 1,868 sketch–text–image triplets for training and 419 triplets for testing.

The three textual levels exhibit progressively increasing semantic granularity and the average lengths of Level1, Level2, and Level3 descriptions are 13.16, 23.10, and 34.13 words, respectively.
This controlled increase reflects systematic enrichment of semantic content rather than abrupt changes in linguistic structure, enabling principled analysis of retrieval performance under varying degrees of textual specificity.
## Dataset File Structure
```bash
dataset
├── captions
│   ├── train.json
│   └── test.json
├── image_splits
│   ├── split.train.json
│   └── split.test.json
├── image
│   ├── 0.png
│   ├── 1.png
│   ├── 2.png
│   └── ...
└── sketch
    ├── 0.png
    ├── 1.png
    ├── 2.png
    └── ...
```
## Download
We upload the dataset on Google Drive: https://drive.google.com/drive/folders/1M7_l2DiWpwqhlvGpP5EuVEY0eM7-nC3a?usp=sharing.
Please visit the link and download the dataset.

## Licence
This project is licensed under the terms of the [LICENSE](LICENSE.md).

## Citation
