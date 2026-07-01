import torch
import random
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from torch.nn import init
from models.xvlm import XVLMBase, XVLMPlusBase


class CoMini(XVLMBase):
    def __init__(self, config, num_classes=None):
        # Initialize the base XVLM model for parallel data
        super().__init__(config, num_classes=num_classes, load_vision_params=False, load_text_params=False,
                         use_contrastive_loss=True, use_matching_loss=True, use_mlm_loss=config['mlm']['is_mlm'],
                         use_bbox_loss=False)
        self.init_params = []

        self.be_hard = config.get('be_hard', False)
        self.be_pose_img = config.get('be_pose_img', False)
        self.be_pose_conv = config.get('pose_conv', False)
        self.t = 0.1
        self.local_weight_text = nn.Parameter(torch.tensor([1.0 for _ in range(56)]))
        self.local_weight_image = nn.Parameter(torch.tensor([1.0 for _ in range(50)]))

    def kl_div(self, x1, y1, x2, y2, t):
        """KL散度损失（用于可选的DDA损失）"""
        x1 = F.normalize(x1, p=2, dim=-1)
        y1 = F.normalize(y1, p=2, dim=-1)
        x2 = F.normalize(x2, p=2, dim=-1)
        y2 = F.normalize(y2, p=2, dim=-1)

        x1_y1 = torch.mm(x1, y1.T) / t
        x2_y2 = torch.mm(x2, y2.T) / t

        log_soft_x1 = F.log_softmax(x1_y1, dim=1)
        soft_x2 = F.softmax(torch.autograd.Variable(x2_y2), dim=1)
        kl = F.kl_div(log_soft_x1, soft_x2, reduction='batchmean')

        return kl



    def forward(self, image, text_ids, text_atts, text_ids_masked=None, masked_pos=None, masked_ids=None,
                idx=None, text_ids_eda=None, text_atts_eda=None,
                pose=None, hard_i=None, hard_i_pose=None, hard_text_ids=None, hard_text_atts=None,
                ):

        image_embeds, image_atts = self.get_vision_embeds(image)
        text_embeds = self.get_text_embeds(text_ids, text_atts)
        
        CSD_feature = self.get_csd_feature(
            image_embeds, image_atts,
            text_embeds, text_atts
        )
        

        z_T_fused, z_V_fused = self.get_fused_features(CSD_feature)
        
        

        loss_copula = self.compute_C2PA_loss(CSD_feature)
        
        loss_ranking = self.compute_fused_ranking_loss(CSD_feature, idx)

        loss_itm = self.get_matching_loss(image_embeds, image_atts, z_V_fused,
                                          text_embeds, text_atts, z_T_fused, idx=idx)
        
        text_embeds_eda = self.get_text_embeds(text_ids_eda, text_atts_eda)
        CSD_feature_eda = self.get_csd_feature(image_embeds, image_atts, text_embeds_eda, text_atts_eda)
        z_T_fused_eda, _ = self.get_fused_features(CSD_feature_eda)
        loss_itc_eda = self.get_contrastive_loss(z_V_fused, z_T_fused_eda, idx=idx)
        loss_itm_eda = self.get_matching_loss(image_embeds, image_atts, z_V_fused,
                                              text_embeds_eda, text_atts_eda, z_T_fused_eda, idx=idx)
        loss_itc = loss_ranking + 0.8 * loss_itc_eda
        loss_itm = loss_itm + 0.8 * loss_itm_eda

        if self.be_hard:
            image_embeds_hard, image_atts_hard = self.get_vision_embeds(hard_i)
            text_embeds_hard = self.get_text_embeds(hard_text_ids, hard_text_atts)

            loss_itm_hard = self.get_matching_loss_hard(image_embeds, image_atts, image_embeds_hard, image_atts_hard,
                                                        text_embeds, text_atts, text_embeds_hard, hard_text_atts)
            loss_itm = loss_itm + loss_itm_hard
        
        loss_itc = torch.tensor(0.0, device=image.device)
        loss_mlm = torch.tensor(0.0, device=image.device)
        
        return loss_itc, loss_itm * 4, loss_mlm, loss_copula, loss_ranking
