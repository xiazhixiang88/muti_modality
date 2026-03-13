from easydict import EasyDict as edict
import yaml
import random
import os
import numpy as np
import torch
import pickle

def get_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
    config = edict(config_dict)
    return config

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    