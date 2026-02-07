import multiprocessing
from argparse import ArgumentParser
from operator import itemgetter
from pathlib import Path
from statistics import mean
from typing import List, Tuple

import clip
import numpy as np
import torch
import torch.nn.functional as F
from clip.model import CLIP
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import squarepad_transform, targetpad_transform, ThangkaDataset
from utils import extract_index_features, collate_fn, element_wise_sum, device

def compute_thangka_test_metrics(relative_test_dataset: ThangkaDataset, clip_model: CLIP, index_features: torch.tensor,
                             index_names: List[str]) -> Tuple[
    float, float, float, float, float, float, float]:
    """
    Compute test metrics on Thangka dataset
    :param relative_val_dataset: Thangka test dataset in relative mode
    :param clip_model: CLIP model
    :param index_features: test index features
    :param index_names: test index names
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :return: the computed test metrics
    """
    # Generate predictions
    predicted_features, reference_names, target_names= generate_thangka_test_predictions(clip_model, relative_test_dataset, index_names, index_features)

    print("Compute Thangka test metrics")

    # # Normalize the index features
    # index_features = F.normalize(index_features, dim=-1).float()

    # target image index: thangka
    index_names_np = np.array(index_names)
    is_thangka = np.array([name.startswith("thangka") for name in index_names_np])

    thangka_index_names = index_names_np[is_thangka]               # (N_thangka,)
    thangka_index_features = index_features[is_thangka]            # (N_thangka, D)
    print(thangka_index_features.shape, thangka_index_names.shape)
    
    # normalize thangka features
    thangka_index_features = F.normalize(thangka_index_features, dim=-1).float()
    
    # Compute the distances and sort the results
    distances = 1 - predicted_features @ thangka_index_features.T
    print(index_features.shape, predicted_features.shape)
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(thangka_index_names)[sorted_indices]
    
    print(sorted_indices.shape) 
    print(sorted_index_names.shape)
    print(type(sorted_index_names), type(reference_names), type(thangka_index_names), type(target_names))
    # print(sorted_index_names.shape, reference_names.shape, index_names.shape, target_names.shape) # (4181, 2297) (4181,) (2297,) (4181,)
    
    # # Compute the ground-truth labels wrt the predictions
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(thangka_index_names)).reshape(len(target_names), -1))

    print(labels.shape)  
    assert torch.equal(torch.sum(labels, dim=-1).int(), torch.ones(len(target_names)).int())

    # Compute the metrics
    recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
    recall_at2 = (torch.sum(labels[:, :2]) / len(labels)).item() * 100
    recall_at3 = (torch.sum(labels[:, :3]) / len(labels)).item() * 100
    recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100

    return recall_at1, recall_at2 ,recall_at3, recall_at5


def generate_thangka_test_predictions(clip_model: CLIP, relative_test_dataset: ThangkaDataset,
                                  index_names: List[str], index_features: torch.tensor) -> \
        Tuple[torch.tensor, List[str], List[str], List[List[str]]]:
    """
    Compute Thangka predictions on the test set
    :param clip_model: CLIP model
    :param relative_val_dataset: Thangka test dataset in relative mode
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :param index_features: test index features
    :param index_names: test index names
    :return: predicted features, reference names, target names and group members
    """
    print("Compute Thangka test predictions")
    relative_val_loader = DataLoader(dataset=relative_test_dataset, batch_size=32, num_workers=8,
                                     pin_memory=True, collate_fn=collate_fn)

    # Get a mapping from index names to index features
    name_to_feat = dict(zip(index_names, index_features))

    # Initialize predicted features, target_names, group_members and reference_names
    predicted_features = torch.empty((0, clip_model.visual.output_dim)).to(device, non_blocking=True)
    target_names = []
    reference_names = []

    for batch_reference_names, batch_target_names, captions in tqdm(
            relative_val_loader):  # Load data
        text_inputs = clip.tokenize(captions).to(device, non_blocking=True)

        # Compute the predicted features
        with torch.no_grad():
            text_features = clip_model.encode_text(text_inputs)
            # Check whether a single element is in the batch due to the exception raised by torch.stack when used with
            # a single tensor
            if text_features.shape[0] == 1:
                reference_image_features = itemgetter(*batch_reference_names)(name_to_feat).unsqueeze(0)
            else:
                reference_image_features = torch.stack(itemgetter(*batch_reference_names)(
                    name_to_feat))  # To avoid unnecessary computation retrieve the reference image features directly from the index features
            # print(batch_reference_names)
            batch_predicted_features = reference_image_features  + text_features

        predicted_features = torch.vstack((predicted_features, F.normalize(batch_predicted_features, dim=-1)))
        target_names.extend(batch_target_names)
        reference_names.extend(batch_reference_names)

    return predicted_features, reference_names, target_names


def thangka_test_retrieval(clip_model: CLIP, preprocess: callable):
    """
    Perform retrieval on Thangka validation set computing the metrics. To combine the features the `combining_function`
    is used
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :param clip_model: CLIP model
    :param preprocess: preprocess pipeline
    """

    clip_model = clip_model.float().eval()

    # Define the validation datasets and extract the index features
    classic_test_dataset = ThangkaDataset('test', 'classic', preprocess)
    index_features, index_names = extract_index_features(classic_test_dataset, clip_model)
    relative_test_dataset = ThangkaDataset('test', 'relative', preprocess)

    return compute_thangka_test_metrics(relative_test_dataset, clip_model, index_features, index_names,
                                    )

def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, default='thangka',required=False, help="should be 'thangka' ")
    parser.add_argument("--clip-model-name", default="RN50x4", type=str, help="CLIP model to use, e.g 'RN50', 'RN50x4'")
    parser.add_argument("--target-ratio", default=1.25, type=float, help="TargetPad target ratio")
    parser.add_argument("--transform", default="targetpad", type=str,
                        help="Preprocess pipeline, should be in ['clip', 'squarepad', 'targetpad'] ")

    args = parser.parse_args()

    clip_model, clip_preprocess = clip.load(args.clip_model_name, device=device, jit=False)
    input_dim = clip_model.visual.input_resolution
    feature_dim = clip_model.visual.output_dim

    if args.clip_model_path:
        print('Trying to load the CLIP model')
        saved_state_dict = torch.load(args.clip_model_path, map_location=device)
        clip_model.load_state_dict(saved_state_dict["CLIP"])
        print('CLIP model loaded successfully')

    if args.transform == 'targetpad':
        print('Target pad preprocess pipeline is used')
        preprocess = targetpad_transform(args.target_ratio, input_dim)
    elif args.transform == 'squarepad':
        print('Square pad preprocess pipeline is used')
        preprocess = squarepad_transform(input_dim)
    else:
        print('CLIP default preprocess pipeline is used')
        preprocess = clip_preprocess

    if args.dataset.lower() == 'thangka': 
        recall_at1, recall_at2,recall_at3,recall_at5 = \
            thangka_test_retrieval(clip_model, preprocess)
        print("thangka results:")
        print(f"{recall_at1 = }")
        print(f"{recall_at2 = }")
        print(f"{recall_at3 = }")
        print(f"{recall_at5 = }")
        
    else:
        raise ValueError("Dataset should be either 'thangka' ")


if __name__ == '__main__':
    main()
