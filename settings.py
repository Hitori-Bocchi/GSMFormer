import torch
import torch.nn as nn

class TeLU(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self,x):

        return x * torch.tanh(torch.exp(x))
