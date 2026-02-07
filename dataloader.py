import json
from pathlib import Path
from typing import List

import os,json
import PIL
import PIL.Image
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

base_path = Path(__file__).absolute().parents[1].absolute()
dataset_path = Path(__file__).absolute().parents[3].absolute() / "datasets"

class ThangkaDataset(Dataset):
    """
       Thangka dataset class which manage Thangka data
       The dataset can be used in 'relative' or 'classic' mode:
           - In 'classic' mode the dataset yield tuples made of (image_name, image)
           - In 'relative' mode the dataset yield tuples made of:
                - (reference_image, target_image, rel_caption) when split == train
                - (reference_name, target_name, rel_caption) when split == test
    """

    def __init__(self, split: str, mode: str, preprocess: callable):
        """
        :param split: dataset split, should be in ['train', 'test']
        :param mode: dataset mode, should be in ['relative', 'classic']:
                  - In 'classic' mode the dataset yield tuples made of (image_name, image)
                  - In 'relative' mode the dataset yield tuples made of:
                        - (reference_image, target_image, rel_caption) when split == train
                        - (reference_name, target_name, rel_caption, group_members) when split == test
        :param preprocess: function which preprocesses the image
        """
        self.preprocess = preprocess
        self.mode = mode
        self.split = split

        if split not in [ 'train', 'test']:
            raise ValueError("split should be in [ 'train', 'test']")
        if mode not in ['relative', 'classic']:
            raise ValueError("mode should be in ['relative', 'classic']")

        # get triplets made by (reference_image, target_image, relative caption)
        with open(dataset_path  / 'captions' / f'{split}.json') as f:
            self.triplets = json.load(f)
        
        # get a mapping from image name to relative path
            with open(dataset_path / 'image_splits' / f'split.{split}.json') as f:
                self.name_to_relpath = json.load(f)

        print(f"tangka {split} dataset in {mode} mode initialized")

    def __getitem__(self, index):
        try:
            if self.mode == 'relative':
                reference_name = self.triplets[index]['sketch_id']
                rel_caption = self.triplets[index]['level1']

                if self.split == 'train':
                    reference_image_path = dataset_path / self.name_to_relpath[reference_name]
                    reference_image = self.preprocess(PIL.Image.open(reference_image_path))
                    target_name = self.triplets[index]['thangka_id']
                    target_image_path = dataset_path / self.name_to_relpath[target_name]
                    target_image = self.preprocess(PIL.Image.open(target_image_path))
                    return reference_image, target_image, rel_caption

                elif self.split == 'test':
                    target_name = self.triplets[index]['thangka_id']
                    return reference_name, target_name, rel_caption

            elif self.mode == 'classic':
                image_name = list(self.name_to_relpath.keys())[index]
                image_path = dataset_path / self.name_to_relpath[image_name]
                image = self.preprocess(PIL.Image.open(image_path))
                return image_name, image

            else:
                raise ValueError("mode should be in ['relative', 'classic']")

        except Exception as e:
            print(f"Exception: {e}")

    def __len__(self):
        if self.mode == 'relative':
            return len(self.triplets)
        elif self.mode == 'classic':
            return len(self.name_to_relpath)
        else:
            raise ValueError("mode should be in ['relative', 'classic']")