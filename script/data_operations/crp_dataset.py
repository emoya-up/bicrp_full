import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import re
import tqdm
from pathlib import Path

from PIL import Image
from torch import tensor
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Resize, CenterCrop
from torchvision.transforms import ToTensor, Normalize

from .preprocessing import cropFace

transform_img = Compose([
        Resize(256),
        CenterCrop(224)
        ])

transform_norm = Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

inverse_norm = Compose([
    Normalize(mean = [ 0., 0., 0. ],
              std = [ 1/0.229, 1/0.224, 1/0.225 ]),
    Normalize(mean = [ -0.485, -0.456, -0.406 ],
              std = [ 1., 1., 1. ]),
    ])

transform = Compose([
    transform_img,
    ToTensor(),
    transform_norm,
])

class BiometricsDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

        self.selfie_labels = self.labels[self.labels["FName"].str.contains("ID") == False]
        

    def __len__(self):
        return len(self.selfie_labels)

    def __getitem__(self, idx):
        label = self.selfie_labels['SetId'].iloc[idx]

        set_dir = '11_sets_Hispanics' if self.selfie_labels['UserRace'].iloc[idx] == 'Hispanic' else '18_sets_Caucasians'
        img_path = f"{self.img_dir}/{set_dir}/{self.selfie_labels['URL'].iloc[idx]}"
        id_path = f"{self.img_dir}/{set_dir}/{self.labels.loc[(self.labels['SetId'] == label) & (self.labels['FName'] == 'ID_1.jpg'), 'URL'].squeeze()}".encode('utf-8').decode('unicode-escape')

        if self.transform:
            err = 0 #error flag in case transform fails
            try:
                img = self.transform(Image.fromarray(cropFace(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(cropFace(id_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            if err:
                exit()
            return img, id, label
        
        if self.target_transform:
            label = self.target_transform(label)

        return img_path, id_path, label
    
class SelfieOnlyDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

        self.selfie_labels = self.labels[self.labels["FName"].str.contains("ID") == False]
        

    def __len__(self):
        return len(self.selfie_labels)

    def __getitem__(self, idx):
        label = self.selfie_labels['SetId'].iloc[idx]

        set_dir = '11_sets_Hispanics' if self.selfie_labels['UserRace'].iloc[idx] == 'Hispanic' else '18_sets_Caucasians'
        img_path = f"{self.img_dir}/{set_dir}/{self.selfie_labels['URL'].iloc[idx]}"
        id_path = f"{self.img_dir}/{set_dir}/{self.labels.loc[(self.labels['SetId'] == label) & (self.labels['FName'] == 'ID_1.jpg'), 'URL'].squeeze()}".encode('utf-8').decode('unicode-escape')

        if self.transform:
            err = 0 #error flag in case transform fails
            try:
                img = self.transform(Image.fromarray(cropFace(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(cropFace(id_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            if err:
                exit()
            return img, idx
        
        if self.target_transform:
            label = self.target_transform(label)

        return img_path, label
    
class IdOnlyDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

        self.selfie_labels = self.labels[self.labels["FName"].str.contains("ID") == False]
        

    def __len__(self):
        return len(self.selfie_labels)

    def __getitem__(self, idx):
        label = self.selfie_labels['SetId'].iloc[idx]

        set_dir = '11_sets_Hispanics' if self.selfie_labels['UserRace'].iloc[idx] == 'Hispanic' else '18_sets_Caucasians'
        img_path = f"{self.img_dir}/{set_dir}/{self.selfie_labels['URL'].iloc[idx]}"
        id_path = f"{self.img_dir}/{set_dir}/{self.labels.loc[(self.labels['SetId'] == label) & (self.labels['FName'] == 'ID_1.jpg'), 'URL'].squeeze()}".encode('utf-8').decode('unicode-escape')

        if self.transform:
            err = 0 #error flag in case transform fails
            try:
                img = self.transform(Image.fromarray(cropFace(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(cropFace(id_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            if err:
                exit()
            return id, idx
        
        if self.target_transform:
            label = self.target_transform(label)

        return id_path, label
    
# custom = BiometricsDataset('data/ID_dataset/selfie_id.csv', 'data/ID_dataset/Selfies ID Images dataset', cropFace)
# loader = DataLoader(custom, shuffle=True)

# # FIXME undeterministic UI behaviour
# # display random (successfully transformed) examples, warnings are printed
# fig, axes = plt.subplots(2)
# for selfie, id, _ in tqdm.tqdm(loader):
#     axes[0].imshow(selfie[0].numpy())
#     axes[1].imshow(id[0].numpy())
#     plt.show()
#     plt.close()

