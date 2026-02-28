import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data as pygData # type: ignore
from torch_geometric.utils import from_networkx # type: ignore
from torch_geometric.loader import DataLoader # type: ignore
from torch_geometric.nn import GCNConv, global_mean_pool  # type: ignore
