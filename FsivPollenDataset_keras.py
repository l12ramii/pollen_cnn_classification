# -*- coding: utf-8 -*-
# Copyright 2024 Francisco José Madrid Cuevas <fjmadrid at uco dot es>
#
# Licensed under creative commons license CC BY-NC-SA 4.0
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://creativecommons.org/licenses/by-nc-sa/4.0/
#
import numpy as np
from tensorflow.keras.utils import Sequence
from PIL import Image


class FsivPollenDataset(Sequence):
    """"Keras data generator for Fsiv Pollen Dataset"""

    def __init__(self, data_dir, split='train', transform=None, batch_size=32, dim=(128, 128), shuffle=True):
        """Initialize FsivPollenDataset.
        Args:
            data_dir (str): Directory where the dataset is stored.
            split (str): Dataset split, either 'train', 'val', 'train_total' or 'test'.
            transform (callable, optional): Optional transform to be applied on a sample.
            batch_size (int): Size of each data batch.
            dim (tuple): Dimensions of the input images, either (128, 128) or (64, 64).
            shuffle (bool): Whether to shuffle the data after each epoch.
        """
        self.data_dir = data_dir
        self.split = split
        self.batch_size = batch_size
        self.transform = transform
        self.dim = dim
        self.shuffle = shuffle
        self.class_names = ["alnus", "betula", "carpinus", "corylus", "cupressaceae", "fagus", "fraxinus", "picea",
                            "pinus", "poaceae", "populus", "quercus", "salix", "tilia", "urticaceae", "unknown"]
        self.class_names_to_ids = {
            "alnus": 0,
            "betula": 1,
            "carpinus": 2,
            "corylus": 3,
            "cupressaceae": 4,
            "fagus": 5,
            "fraxinus": 6,
            "picea": 7,
            "pinus": 8,
            "poaceae": 9,
            "populus": 10,
            "quercus": 11,
            "salix": 12,
            "tilia": 13,
            "urticaceae": 14,
            "unknown": 15
        }
        self.data = self.load_data()
        self.indexes = np.arange(len(self.data))
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.data) / self.batch_size))

    def __getitem__(self, idx):
        indices = self.indexes[idx *
                               self.batch_size:(idx + 1) * self.batch_size]
        X = np.empty(
            (self.batch_size, *self.dim, 1), dtype=np.float32)
        y = np.empty((self.batch_size), dtype=np.int32)
        for i, idx in enumerate(indices):
            parts = self.data[idx].split(',')
            sample = np.array(Image.open(self.data_dir+'/'+parts[0]).convert(
                'L')).astype(np.float32)
            labelId = self.class_names_to_ids[parts[1]]
            if self.transform:
                sample = self.transform(sample)
            X[i,] = np.expand_dims(sample, axis=-1)
            y[i] = labelId
        return X, y

    def on_epoch_end(self):
        if self.shuffle == True:
            np.random.shuffle(self.indexes)

    def load_data(self):
        data = []
        with open(self.data_dir+'/'+self.split+'.csv', 'rt') as f:
            line = f.readline()  # skip header
            for line in f:
                data.append(line.strip())
        return data
