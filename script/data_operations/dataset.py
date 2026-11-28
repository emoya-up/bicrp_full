import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import re
import tqdm
import random
import json

from pathlib import Path

from typing import Dict, List, Tuple, Optional
from PIL import Image
from torch import tensor
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Resize, CenterCrop
from torchvision.transforms import ToTensor, Normalize

from .preprocessing import crop_face_mtcnn, crop_face_haar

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
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None, display=False):
        self.labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform
        self.display = display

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
                img = self.transform(Image.fromarray(crop_face_haar(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(crop_face_haar(id_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            if err:
                exit()
            return img, id, idx
        
        if self.target_transform:
            label = self.target_transform(label)

        return img_path, id_path, idx
    
    def getitem_by_label(self, label, num):
        idx_list = self.labels.index[self.labels['SetId'] == label].tolist()
        idx = idx_list[num]

        set_dir = '11_sets_Hispanics' if self.labels['UserRace'].iloc[idx] == 'Hispanic' else '18_sets_Caucasians'
        img_path = f"{self.img_dir}/{set_dir}/{self.labels['URL'].iloc[idx]}"
        id_path = f"{self.img_dir}/{set_dir}/{self.labels.loc[(self.labels['SetId'] == label) & (self.labels['FName'] == 'ID_1.jpg'), 'URL'].squeeze()}".encode('utf-8').decode('unicode-escape')

        if self.transform:
            err = 0 #error flag in case transform fails
            try:
                img = self.transform(Image.fromarray(crop_face_haar(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(crop_face_haar(id_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            if err:
                exit()
            # emulates Pytorch super of __getitem__
            return img.unsqueeze(0), id.unsqueeze(0), [label]
        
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
                img = self.transform(Image.fromarray(crop_face_haar(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(crop_face_haar(id_path)))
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
                img = self.transform(Image.fromarray(crop_face_haar(img_path)))
            except LookupError as e:
                print(e)
                print("Exiting due to unknown path")
                err = 1
            try:
                id = self.transform(Image.fromarray(crop_face_haar(id_path)))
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
    
class MIDVDataset(Dataset):
    """
    Expected directory structure:
        root/
            annotations/
                <doc_type>/          e.g. alb_id, aze_passport, esp_id, ...
                    <person_id>.json     e.g. 00.json, 01.json, ...
            images/
                <doc_type>/
                    <person_id>/          e.g. 00, 01, ...
                        *.jpg

    Each <person_id> within a <doc_type> represents a unique person.
    Face crops are extracted from each image using the "face" rect
    annotation stored in the corresponding VIA-style JSON file.
    The dataset returns (image1, image2, label), where image1 and image2
    are face crops of the same person.
    """
     
    def __init__(
            self,
            root: str,
            doc_types: List[str] = None,
            transform=None,
            annotations_subdir: str = "annotations",
            images_subdir: str = "images",
            face_field_name: str = "face",
            margin: float = 0.0,
            seed: int = None,
        ):
            self.root = Path(root)
            self.annotations_root = self.root / annotations_subdir
            self.images_root = self.root / images_subdir
            self.transform = transform
            self.face_field_name = face_field_name
            self.margin = margin  # relative margin added around the face rect

            if seed is not None:
                random.seed(seed)

            if doc_types is None:
                doc_types = sorted(
                    [d.name for d in self.images_root.iterdir() if d.is_dir()]
                )
            self.doc_types = doc_types

            # label -> list of (image_path, face_rect) tuples
            self.person_to_faces: Dict[int, List[Tuple[Path, Tuple[int, int, int, int]]]] = {}
            self.label_names: Dict[int, str] = {}

            self._build_index()

            # Keep only persons with at least 2 usable face crops
            self.valid_labels = [
                label for label, items in self.person_to_faces.items() if len(items) >= 2
            ]

            if len(self.valid_labels) == 0:
                raise RuntimeError("No person with at least 2 valid face crops found.")

    def _build_index(self):
        label_counter = 0
        for doc_type in self.doc_types:
            ann_dir = self.annotations_root / doc_type
            img_dir = self.images_root / doc_type
            if not ann_dir.is_dir() or not img_dir.is_dir():
                continue

            json_files = sorted(ann_dir.glob("*.json"))
            for json_path in json_files:
                person_id = json_path.stem  # e.g. "00"
                person_img_dir = img_dir / person_id
                if not person_img_dir.is_dir():
                    continue

                faces = self._parse_annotation(json_path, person_img_dir)
                if len(faces) == 0:
                    continue

                label = label_counter
                self.person_to_faces[label] = faces
                self.label_names[label] = f"{doc_type}_{person_id}"
                label_counter += 1

    def _parse_annotation(
        self, json_path: Path, person_img_dir: Path
    ) -> List[Tuple[Path, Tuple[int, int, int, int]]]:
        with open(json_path, "r") as f:
            data = json.load(f)

        img_metadata = data.get("_via_img_metadata", {})
        faces = []

        for _, entry in img_metadata.items():
            filename = entry.get("filename")
            if filename is None:
                continue

            img_path = person_img_dir / filename
            if not img_path.is_file():
                continue

            face_rect = self._extract_face_rect(entry.get("regions", []))
            if face_rect is not None:
                faces.append((img_path, face_rect))

        return faces

    def _extract_face_rect(self, regions: list) -> Optional[Tuple[int, int, int, int]]:
        for region in regions:
            region_attrs = region.get("region_attributes", {})
            if region_attrs.get("field_name") != self.face_field_name:
                continue

            shape_attrs = region.get("shape_attributes", {})
            if shape_attrs.get("name") != "rect":
                continue

            x = shape_attrs.get("x")
            y = shape_attrs.get("y")
            w = shape_attrs.get("width")
            h = shape_attrs.get("height")
            if None in (x, y, w, h):
                continue

            return (x, y, w, h)

        return None

    def __len__(self):
        return len(self.valid_labels)

    def _load_face_crop(self, path: Path, rect: Tuple[int, int, int, int]) -> Image.Image:
        img = Image.open(path).convert("RGB")
        x, y, w, h = rect

        if self.margin > 0:
            mx = int(w * self.margin)
            my = int(h * self.margin)
            x -= mx
            y -= my
            w += 2 * mx
            h += 2 * my

        # Clip crop box to image bounds
        img_w, img_h = img.size
        left = max(0, x)
        top = max(0, y)
        right = min(img_w, x + w)
        bottom = min(img_h, y + h)

        return img.crop((left, top, right, bottom))

    def __getitem__(self, idx: int):
        label = self.valid_labels[idx]
        items = self.person_to_faces[label]

        (path1, rect1), (path2, rect2) = random.sample(items, 2)

        img1 = self._load_face_crop(path1, rect1)
        img2 = self._load_face_crop(path2, rect2)

        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, str(label)

    def get_label_name(self, label: int) -> str:
        """Returns the readable name (doc_type_personid) for a given label."""
        return self.label_names[label]

    @property
    def num_classes(self) -> int:
        return len(self.person_to_faces)
    
# custom = MIDVDataset()
# loader = DataLoader(custom, shuffle=True)

# # FIXME undeterministic UI behaviour
 # fig, axes = plt.subplots(2)
# for selfie, id, _ in tqdm.tqdm(loader):
#     axes[0].imshow(selfie[0].numpy())
#     axes[1].imshow(id[0].numpy())
#     plt.show()
#     plt.close()

