import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyMIL(nn.Module):
    def __init__(self, args):
        super().__init__()
        clam_args = args.clam_args
        embed_dim = clam_args.embed_dim
        n_classes = clam_args.n_classes
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 1),
            nn.Softmax(dim=0)
        )
        self.classifier = nn.Linear(embed_dim, n_classes)

    def forward(self, h, label=None, instance_eval=False, return_features=False, attention_only=False):
        a = self.attention(h)
        wsi_encode = torch.mm(a.t(), h) 
        total_inst_loss = torch.tensor(0.0).to(h.device)
        logits = self.classifier(wsi_encode)
        raw = 0
        return wsi_encode, logits, raw, total_inst_loss  