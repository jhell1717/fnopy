import numpy as np
import pandas as pd

from dataclasses import dataclass

from torch.utils.data import DataLoader, Dataset
from torch.utils.data import random_split

import torch
import glob
import os

import glob
import os
import numpy as np

class Data:
    def __init__(self, all_case_dirs, resolution,channels):
        self.all_case_dirs = all_case_dirs
        self.resolution = resolution
        self.channels = channels

    def process_all_data(self):
        mass_flows = []
        test_id = []
        exit_flowfields = []
        inlet_flowfields = []  # <-- NEW
        geom_params = []

        for i in self.all_case_dirs:
            flow_setting = self._extract_flow(i)
            inlet, exit, case_index = self._get_data(i)
            geometry_lookup = self._get_geom_params(case_index)
            
            # Assumes one-to-one correspondence between inlet and exit files
            for inlet_file, exit_file in zip(inlet, exit):
                case_name, exit_data = self._get_flowfield(exit_file)
                _, inlet_data = self._get_flowfield(inlet_file)

                mass_flows.append(float(flow_setting))
                test_id.append(case_name)

                # Reshape to (channels, resolution, resolution)
                exit_flowfields.append(exit_data.reshape(self.channels, self.resolution, self.resolution))
                inlet_flowfields.append(inlet_data.reshape(self.channels, self.resolution, self.resolution))

                geom_params.append(geometry_lookup[int(case_name)])

        return (
            np.array(mass_flows),
            np.array(test_id),
            np.array(exit_flowfields),
            np.array(inlet_flowfields),  # <-- NEW RETURN
            np.array(geom_params)
        )

    def _extract_flow(self,case_dir):
        return case_dir.split("\\")[-1].split("_")[-1]
    
    def _get_geom_params(self,case_index):
        df = pd.read_csv(case_index, index_col=0)
        geometry_lookup = {idx: row.to_numpy() for idx, row in df.iterrows()}
        return geometry_lookup
    
    def _get_data(self,case_dir):
        case_index = os.path.join(case_dir, "CaseIndex.csv")  # Case index file.
        inlet = sorted(glob.glob(os.path.join(case_dir, "processed*/inlet/*.csv")))
        exit = sorted(glob.glob(os.path.join(case_dir, "processed*/exit/*.csv")))
        return inlet, exit, case_index

    def _get_flowfield(self,field_file):
        case_name = os.path.basename(field_file).split(".")[0].split("_")[-1]
        data = np.loadtxt(rf"{field_file}", delimiter=",")
        return case_name, data
    

class FlowGeomDataset(Dataset):
    def __init__(self,case_dirs,resolution=50,channels = 6):
        self.channels = channels
        self.resolution = resolution
        self.flow_inputs,self.flow_exit,self.geom_params,self.mass_flow = self._get_data(case_dirs)
        

    def __len__(self):
        return len(self.flow_inputs)
    
    def __getitem__(self,idx):
        return self.flow_inputs[idx],self.flow_exit[idx],self.geom_params[idx],self.mass_flow[idx]
    
    def _get_data(self,data_path):
        data = Data(data_path,resolution=self.resolution,channels=self.channels)
        mass_flows, test_id, exit_flowfields, inlet_flowfields, geom_params = data.process_all_data()
        inlet_flowfields,exit_flowfields = np.nan_to_num(inlet_flowfields,nan=0.0), np.nan_to_num(exit_flowfields,nan=0.0)
        inlet_norm,exit_norm = self._format_fields(inlet_flowfields,exit_flowfields)
        return torch.tensor(inlet_norm,dtype=torch.float32),torch.tensor(exit_norm,dtype=torch.float32),torch.tensor(geom_params,dtype=torch.float32),torch.tensor(mass_flows,dtype=torch.float32)
    
    def _format_fields(self,inlet,exit):
        channel_means = inlet.mean(axis=(0, 2, 3))   # shape: (C,)
        channel_stds  = inlet.std(axis=(0, 2, 3))    # shape: (C,)
        target_means = exit.mean(axis=(0, 2, 3))
        target_stds  = exit.std(axis=(0, 2, 3))

        inlets_norm = np.zeros_like(inlet)
        exit_norm = np.zeros_like(exit)

        for c in range(inlet.shape[1]):
            inlets_norm[:, c] = (inlet[:, c] - channel_means[c]) / channel_stds[c]
            exit_norm[:, c] = (exit[:, c] - target_means[c]) / target_stds[c]
        return inlets_norm, exit_norm 

    def _normalize(data, means, stds):
        return (data - means[:, None, None]) / stds[:, None, None]


class Loaders:
    def __init__(self,dataset,train_size=0.5,val_size=0.25):
        self.dataset = dataset
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = 1 - self.train_size - self.val_size

    def _split_data(self):
        return random_split(self.dataset,[self.train_size,self.val_size,self.test_size])
    
    def create_dataloaders(self,batch_size=32):
        train_dataset, val_dataset, test_dataset = self._split_data()
        return DataLoader(train_dataset,batch_size=batch_size,shuffle=True), DataLoader(val_dataset,batch_size=batch_size,shuffle=False), DataLoader(test_dataset,batch_size=batch_size,shuffle=False)