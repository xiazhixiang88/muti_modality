import torch.nn as nn
import torch

# class LaterFusion(nn.Module):
#     def __init__(self, args):
#         super(LaterFusion, self).__init__()
#         LaterFusion_args = args.LaterFusion_args
#         embed_dim = LaterFusion_args.embed_dim
#         self.wsi_proj = nn.Linear(LaterFusion_args.wsi_input_dim, embed_dim)
#         self.clin_proj = nn.Sequential(
#             nn.Linear(LaterFusion_args.clin_input_dim, embed_dim),
#             nn.LayerNorm(embed_dim),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#         )
#         self.wsi_attn = nn.Linear(embed_dim, 1)
#         self.clin_attn = nn.Linear(embed_dim, 1)
#         self.classifier = nn.Sequential(
#             nn.Linear(embed_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, LaterFusion_args.n_classes)
#         )

#     def forward(self, wsi_feat, clin_feat, us_feat):
#         wsi_feat_proj = self.wsi_proj(wsi_feat).unsqueeze(1)
#         clin_feat_proj = self.clin_proj(clin_feat).unsqueeze(1)
#         wsi_attn = self.wsi_attn(wsi_feat_proj)
#         clin_attn = self.clin_attn(clin_feat_proj)
#         fusion_feat = clin_feat_proj * clin_attn + wsi_feat_proj * wsi_attn
#         logits = self.classifier(fusion_feat.squeeze(1))
        
#         return logits

class ConcatFusion(nn.Module):
    def __init__(self, args):
        super(ConcatFusion, self).__init__()
        self.args = args
        LaterFusion_args = self.args.LaterFusion_args
        self.embed_dim_wsi = LaterFusion_args.embed_dim_wsi
        self.embed_dim_clin = LaterFusion_args.embed_dim_clin
        self.embed_dim_us = LaterFusion_args.embed_dim_us
        
        self.wsi_input_dim = LaterFusion_args.wsi_input_dim
        self.clin_input_dim = LaterFusion_args.clin_input_dim
        self.us_input_dim = LaterFusion_args.us_input_dim
        
        self.n_classes = LaterFusion_args.n_classes
        if self.args.load_wsi_feature:
            self.embed_dim_fusion = self.embed_dim_clin + self.embed_dim_us + self.embed_dim_wsi
        else:
            self.embed_dim_fusion = self.embed_dim_clin + self.embed_dim_us
                    
        self.dropout_rate = LaterFusion_args.dropout

        self.wsi_proj = nn.Sequential(
            nn.Linear(self.wsi_input_dim, self.embed_dim_wsi),
            nn.LayerNorm(self.embed_dim_wsi), 
            nn.Dropout(self.dropout_rate) 
        )
        
        self.clin_proj = nn.Sequential(
            nn.Linear(self.clin_input_dim, self.embed_dim_clin),
            nn.LayerNorm(self.embed_dim_clin),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        self.us_proj = nn.Sequential(
            nn.Linear(self.us_input_dim, self.embed_dim_us),
            nn.LayerNorm(self.embed_dim_us),
            nn.Dropout(self.dropout_rate)
        )
        
        # 2. 多模态拼接融合（核心改进：拼接后轻量融合，而非注意力加权）
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.embed_dim_fusion, self.embed_dim_fusion//2),  # 降维融合，减少参数
            nn.LayerNorm(self.embed_dim_fusion//2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)  # 进一步抑制WSI噪声
        )
        
        # 3. 最终分类头（保持简洁，减少过拟合）
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim_fusion//2, 16),
            nn.LayerNorm(16), 
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(16, self.n_classes)
        )
        
        self.wsi_gate = nn.Sequential(
            nn.Linear(self.embed_dim_wsi, 1),
            nn.Sigmoid()  # 输出0-1权重，动态抑制WSI噪声
        )

    def forward(self, wsi_feat, clin_feat, us_feat):
        # 1. 各模态特征投影（维度统一为embed_dim）
        clin_feat_proj = self.clin_proj(clin_feat)  # [B, embed_dim]
        us_feat_proj = self.us_proj(us_feat)  # [B, embed_dim]
        
        if self.args.load_wsi_feature:
            wsi_feat_proj = self.wsi_proj(wsi_feat)  # [B, embed_dim]
            wsi_gate_weight = self.wsi_gate(wsi_feat_proj)
            wsi_feat_proj = wsi_feat_proj * wsi_gate_weight
            concat_feat = torch.cat([us_feat_proj, clin_feat_proj, wsi_feat_proj], dim=1) 
        else:
            concat_feat = torch.cat([us_feat_proj, clin_feat_proj], dim=1)
        
        # 4. 轻量融合（降维+正则化，减少拼接后的参数和噪声）
        fusion_feat = self.fusion_layer(concat_feat)  # [B, embed_dim]
        
        # 5. 分类预测
        logits = self.classifier(fusion_feat)  # [B, n_classes]
        
        return {"logits": logits}
    
    
class CrossGuidedFusion(nn.Module):
    def __init__(self, args):
        super(CrossGuidedFusion, self).__init__()
        self.args = args
        LaterFusion_args = self.args.LaterFusion_args
        
        self.embed_dim_wsi = LaterFusion_args.embed_dim_wsi
        self.embed_dim_clin = LaterFusion_args.embed_dim_clin
        self.embed_dim_us = LaterFusion_args.embed_dim_us
        
        self.wsi_input_dim = LaterFusion_args.wsi_input_dim
        self.clin_input_dim = LaterFusion_args.clin_input_dim
        self.us_input_dim = LaterFusion_args.us_input_dim
        
        self.n_classes = LaterFusion_args.n_classes
        self.dropout_rate = LaterFusion_args.dropout

        # 1. 独立模态投影层 (保持你原有的优秀设计)
        self.wsi_proj = nn.Sequential(
            nn.Linear(self.wsi_input_dim, self.embed_dim_wsi),
            nn.LayerNorm(self.embed_dim_wsi), 
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate) 
        )
        self.clin_proj = nn.Sequential(
            nn.Linear(self.clin_input_dim, self.embed_dim_clin),
            nn.LayerNorm(self.embed_dim_clin),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        self.us_proj = nn.Sequential(
            nn.Linear(self.us_input_dim, self.embed_dim_us),
            nn.LayerNorm(self.embed_dim_us),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        # 🌟 2. 核心创新：跨模态门控网络 (Cross-Modal Gate)
        # 输入是强模态(Clin + US)的维度，输出是WSI的维度
        strong_dim = self.embed_dim_clin + self.embed_dim_us
        self.cross_gate = nn.Sequential(
            nn.Linear(strong_dim, strong_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(strong_dim // 2, self.embed_dim_wsi),
            nn.Sigmoid()  # 输出 0~1 的权重向量，精确控制WSI的每一个特征通道
        )

        if self.args.load_wsi_feature:
            self.embed_dim_fusion = self.embed_dim_clin + self.embed_dim_us + self.embed_dim_wsi
        else:
            self.embed_dim_fusion = self.embed_dim_clin + self.embed_dim_us
                  
        # 3. 轻量化拼接后融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.embed_dim_fusion, self.embed_dim_fusion // 2),  
            nn.LayerNorm(self.embed_dim_fusion // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        # 4. 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim_fusion // 2, 16),
            nn.LayerNorm(16), 
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(16, self.n_classes)
        )

    def forward(self, wsi_feat, clin_feat, us_feat):
        # 1. 提取各模态特征
        clin_feat_proj = self.clin_proj(clin_feat)  # [B, embed_dim_clin]
        us_feat_proj = self.us_proj(us_feat)        # [B, embed_dim_us]
        
        if self.args.load_wsi_feature:
            wsi_feat_proj = self.wsi_proj(wsi_feat) # [B, embed_dim_wsi]
            
            # 🌟 核心逻辑：用强模态生成指导权重，过滤 WSI 噪声
            strong_context = torch.cat([clin_feat_proj, us_feat_proj], dim=1)
            wsi_gate_weight = self.cross_gate(strong_context) # [B, embed_dim_wsi]
            
            # 元素级相乘 (Element-wise multiplication)，让临床和超声决定WSI特征的去留
            wsi_feat_filtered = wsi_feat_proj * wsi_gate_weight
            
            # 将过滤后的纯净 WSI 特征与其他模态拼接
            concat_feat = torch.cat([us_feat_proj, clin_feat_proj, wsi_feat_filtered], dim=1) 
        else:
            concat_feat = torch.cat([us_feat_proj, clin_feat_proj], dim=1)
        
        # 后续融合与分类
        fusion_feat = self.fusion_layer(concat_feat)  
        logits = self.classifier(fusion_feat)  
        
        return {"logits": logits}
    
    
class OrthogonalFusion(nn.Module):
    def __init__(self, args):
        super(OrthogonalFusion, self).__init__()
        self.args = args
        LaterFusion_args = self.args.LaterFusion_args
        
        self.hidden_dim = 256  
        self.n_classes = LaterFusion_args.n_classes
        self.dropout_rate = LaterFusion_args.dropout

        self.wsi_proj = nn.Sequential(
            nn.Linear(LaterFusion_args.wsi_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        self.clin_proj = nn.Sequential(
            nn.Linear(LaterFusion_args.clin_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        self.us_proj = nn.Sequential(
            nn.Linear(LaterFusion_args.us_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        self.strong_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.wsi_refine = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        if self.args.load_wsi_feature:
            fusion_dim = self.hidden_dim * 2 
        else:
            fusion_dim = self.hidden_dim
            
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2), 
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(fusion_dim // 2, self.n_classes)
        )

    def forward(self, wsi_feat, clin_feat, us_feat):
        clin_h = self.clin_proj(clin_feat)
        us_h = self.us_proj(us_feat)
        
        strong_context = self.strong_fusion(torch.cat([clin_h, us_h], dim=-1))
        
        if self.args.load_wsi_feature:
            wsi_h = self.wsi_proj(wsi_feat)
            
            # 计算点积 <W, S>
            dot_product = (wsi_h * strong_context).sum(dim=-1, keepdim=True)
            norm_strong = (strong_context * strong_context).sum(dim=-1, keepdim=True) + 1e-8
            
            # 计算投影向量 
            projection = (dot_product / norm_strong) * strong_context
            
            wsi_orthogonal = wsi_h - projection
            wsi_unique = self.wsi_refine(wsi_orthogonal)
            
            # 级联融合
            concat_feat = torch.cat([strong_context, wsi_unique], dim=-1)
        else:
            concat_feat = strong_context
            
        logits = self.classifier(concat_feat)
        
        return {"logits": logits}
    


class SemanticOrthogonalFusion(nn.Module):
    def __init__(self, args):
        super(SemanticOrthogonalFusion, self).__init__()
        self.args = args
        self.mode = self.args.mode
        LaterFusion_args = self.args.LaterFusion_args
        
        self.hidden_dim = 256  
        self.n_classes = LaterFusion_args.n_classes
        self.dropout_rate = LaterFusion_args.dropout

        # 1. 模态独立投影层
        self.wsi_proj = nn.Sequential(
            nn.Linear(LaterFusion_args.wsi_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        self.clin_proj = nn.Sequential(
            nn.Linear(LaterFusion_args.clin_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        self.us_proj = nn.Sequential(
            nn.Linear(LaterFusion_args.us_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        self.strong_mode_count = sum(['us' in self.mode, 'clin' in self.mode])
        
        # 2. 强模态基准构建 (Clinical + US)
        self.strong_context_net = nn.Sequential(
            nn.Linear(self.hidden_dim * self.strong_mode_count, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # ==========================================
        # 🌟 核心改进：跨模态语义映射器 (Cross-Modal Translator)
        # 负责跨越语义鸿沟，用强模态去预测/翻译 WSI 中的重叠信息
        # ==========================================
        self.semantic_translator = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim) # 输出预测的共享WSI特征
        )
        
        # 3. WSI 特异性特征精炼层
        self.wsi_refine = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        # 4. 最终分类头
        fusion_dim = self.hidden_dim * 2 if "wsi" in self.mode else self.hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2), 
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(fusion_dim // 2, self.n_classes)
        )

    def forward(self, wsi_feat, clin_feat, us_feat):
            
        if self.strong_mode_count == 2:
            clin_h = self.clin_proj(clin_feat)
            us_h = self.us_proj(us_feat)
            strong_context = self.strong_context_net(torch.cat([clin_h, us_h], dim=-1))
        elif 'clin' in self.mode:
            clin_h = self.clin_proj(clin_feat)
            strong_context = self.strong_context_net(clin_h)
        elif 'us' in self.mode:
            us_h = self.us_proj(us_feat)
            strong_context = self.strong_context_net(us_h)
            
        aux_loss = 0.0 # 初始化辅助损失
        
        if 'wsi' in self.mode:
            wsi_h = self.wsi_proj(wsi_feat)
            wsi_shared_pred = self.semantic_translator(strong_context)
            
            # ==========================================
            # 显式约束 1：对齐损失 (Alignment Loss)
            align_loss = nn.functional.mse_loss(wsi_shared_pred, wsi_h.detach())
            
            wsi_unique_raw = wsi_h - wsi_shared_pred
            
            # ==========================================
            # 显式约束 2：正交惩罚 (Orthogonal Penalty)
            cos_sim = nn.functional.cosine_similarity(wsi_unique_raw, strong_context, dim=-1)
            ortho_loss = torch.mean(torch.abs(cos_sim))
            
            aux_loss = align_loss + 0.3 * ortho_loss
            
            wsi_unique = self.wsi_refine(wsi_unique_raw)
            concat_feat = torch.cat([strong_context, wsi_unique], dim=-1)
        else:
            concat_feat = strong_context
            
        logits = self.classifier(concat_feat)
        
        return {"logits": logits, "aux_loss": aux_loss}