import torch
import torch.nn as nn

class ClinicalModel(nn.Module):
    def __init__(self, args, input_dim=8, output_dim=128):
        """
        input_dim: 临床特征的数量（对应你 X_train.shape[1]）
        output_dim: 映射到高维空间的维度，方便与 WSI 特征拼接
        """
        super(ClinicalModel, self).__init__()
        clin_args = args.clin_args
        input_dim = clin_args.input_dim
        output_dim = clin_args.output_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(64, output_dim),
            # nn.ReLU()
        )
        
        self.classifier = nn.Linear(output_dim, clin_args.n_classes)
    def forward(self, x):
        encode = self.encoder(x)
        logits = self.classifier(encode)
        return encode, logits