from .clam import CLAM_SB, CLAM_MB
from .tinymil import TinyMIL
from .clinical import ClinicalModel
from .us import US_MultiView_Net
from .fusion_network import ConcatFusion, CrossGuidedFusion, OrthogonalFusion, SemanticOrthogonalFusion
import torch.nn as nn
import torch


class fusion(nn.Module):
    def __init__(self, args):
        super(fusion, self).__init__()
        self.args = args
        self.mode = args.mode
        self.wsi_model = CLAM_SB(args)
        self.clin_model = ClinicalModel(args)
        self.us_model = US_MultiView_Net(args)
        self.fusion_model = SemanticOrthogonalFusion(args)
        
    def forward(self, wsi_modality, clin_modality, us_modality, wsi_feature, instance_eval, label=None):
        aux_loss = torch.tensor(0.0).to(clin_modality.device)
        wsi_encode, clin_encode, us_encode = None, None, None
        if 'wsi' in self.mode:
            wsi_encode = wsi_feature
        if 'clin' in self.mode:
            clin_encode, _ = self.clin_model(clin_modality)
        if 'us' in self.mode:
            us_encode, _ = self.us_model(us_modality)
            
        if len(self.mode) > 1:
            # wsi_encode, _, _, instance_loss = self.wsi_model(h=wsi_modality, label=label, instance_eval=instance_eval)
            model_return = self.fusion_model(wsi_encode, clin_encode, us_encode)
            logits = model_return["logits"]
            if "aux_loss" in model_return.keys():
                aux_loss = model_return["aux_loss"]
                
        elif self.mode[0] == 'wsi':
            wsi_encode, logits, _,  aux_loss = self.wsi_model(h=wsi_modality, label=label, instance_eval=instance_eval)
        elif self.mode[0] == 'clin':
            _, logits = self.clin_model(clin_modality)
        elif self.mode[0] == 'us':
            _, logits = self.us_model(us_modality)
        return {"logits": logits, "aux_loss": aux_loss}