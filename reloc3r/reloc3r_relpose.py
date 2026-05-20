

# from copy import deepcopy
# import os
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12
# from functools import partial
# import reloc3r.utils.path_to_croco
# from reloc3r.patch_embed import ManyAR_PatchEmbed
# from models.pos_embed import RoPE2D 
# from models.blocks import Block, DecoderBlock
# from reloc3r.pose_head import PoseHead
# from reloc3r.utils.misc import freeze_all_params, transpose_to_landscape
# from pdb import set_trace as bb
# from huggingface_hub import PyTorchModelHubMixin
# from mast3r.catmlp_dpt_head import mast3r_head_factory
# #import mast3r.utils.path_to_dust3r # noqa

# # parts of the code adapted from 
# # 'https://github.com/naver/croco/blob/743ee71a2a9bf57cea6832a9064a70a0597fcfcb/models/croco.py#L21'
# # 'https://github.com/naver/dust3r/blob/c9e9336a6ba7c1f1873f9295852cea6dffaf770d/dust3r/model.py#L46'

# # ===== FAR-inspired Correspondence-Aware Transformer =====
# class FusionTransformer(nn.Module):
#     """
#     FAR-inspired Correspondence-Aware Transformer for generating fusion weights.
#     Based on LocalFeatureTransformerRegressor from FAR implementation.
#     """
#     def __init__(self, dim=256, heads=4, depth=2, mlp_ratio=4.0):
#         super().__init__()
#         self.dim = dim
#         self.heads = heads
#         self.depth = depth
        
#         # Multi-layer transformer blocks (inspired by FAR CrossAttention)
#         self.transformer_blocks = nn.ModuleList([
#             Block(dim, heads, mlp_ratio=mlp_ratio, qkv_bias=True, 
#                   norm_layer=nn.LayerNorm, rope=None)
#             for _ in range(depth)
#         ])
        
#         # Feature projection for correspondence embeddings (descriptor_dim * 2 -> dim)
#         self.feature_proj = nn.Linear(dim * 2, dim)
        
#         # Alpha (fusion weight) prediction head
#         self.alpha_head = nn.Sequential(
#             nn.Linear(dim, dim // 2),
#             nn.ReLU(inplace=True),
#             nn.Linear(dim // 2, 1),
#             nn.Sigmoid()
#         )
        
#         # Correspondence weight prediction head
#         self.correspondence_weight_head = nn.Sequential(
#             nn.Linear(dim, dim // 2),
#             nn.ReLU(inplace=True),
#             nn.Linear(dim // 2, 1)
#         )
        
#         # Initialize weights
#         self.apply(self._init_weights)
    
#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             torch.nn.init.xavier_uniform_(m.weight)
#             if m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
    
#     def forward(self, desc1, desc2):
#         """
#         Args:
#             desc1: Descriptor from view1 [B, N, D]
#             desc2: Descriptor from view2 [B, N, D]
#         Returns:
#             alpha: Global fusion weight [B, 1]
#             w_i: Per-correspondence weights [B, N]
#         """
#         B, N, D = desc1.shape
        
#         # Concatenate descriptors to form correspondence embeddings
#         correspondence_emb = torch.cat([desc1, desc2], dim=-1)  # [B, N, 2*D]
        
#         # Handle dimension mismatch by recreating feature_proj if needed
#         if correspondence_emb.shape[-1] != self.feature_proj.in_features:
#             print(f"Warning: Descriptor dimension mismatch. Expected {self.feature_proj.in_features//2}, got {D}")
#             print(f"Recreating feature_proj layer: {correspondence_emb.shape[-1]} -> {self.dim}")
#             self.feature_proj = nn.Linear(correspondence_emb.shape[-1], self.dim).to(correspondence_emb.device)
        
#         # Project to transformer dimension
#         x = self.feature_proj(correspondence_emb)  # [B, N, dim]
        
#         # Apply transformer blocks
#         for block in self.transformer_blocks:
#             x = block(x, x)  # [B, N, dim] - pass x as both input and position
        
#         # Global pooling for alpha prediction
#         x_global = x.mean(dim=1)  # [B, dim]
#         alpha = self.alpha_head(x_global)  # [B, 1]
        
#         # Per-correspondence weights
#         w_i_logits = self.correspondence_weight_head(x).squeeze(-1)  # [B, N]
#         w_i = F.softmax(w_i_logits, dim=-1)  # [B, N]
        
#         return alpha, w_i
# class Reloc3rRelpose(nn.Module, PyTorchModelHubMixin):
#     def __init__(self,
#                  img_size=512,          # input image size
#                  patch_size=16,         # patch_size 
#                  enc_embed_dim=1024,    # encoder feature dimension
#                  enc_depth=24,          # encoder depth 
#                  enc_num_heads=16,      # encoder number of heads in the transformer block 
#                  dec_embed_dim=768,     # decoder feature dimension 
#                  dec_depth=12,          # decoder depth 
#                  dec_num_heads=12,      # decoder number of heads in the transformer block 
#                  mlp_ratio=4,
#                  norm_layer=partial(nn.LayerNorm, eps=1e-6),
#                  norm_im2_in_dec=True,  # whether to apply normalization of the 'memory' = (second image) in the decoder 
#                  pos_embed='RoPE100',   # positional embedding (either cosine or RoPE100)
                
#                  # --- MASt3r Head Specific Args (set to MASt3R defaults) ---
#                  mast3r_output_mode='pts3d+desc24', # Default MASt3R outputs pts3d and 32-dim desc, can use 32
#                  mast3r_head_type='catmlp+dpt',    # Default MASt3R head type
#                  mast3r_desc_mode=('norm'),        # Default descriptor normalization
#                  mast3r_two_confs=True,           # Default single confidence map for both
#                  mast3r_conf_mode=('exp', 1, float('inf')), # Default confidence mapping
#                  mast3r_desc_conf_mode=('exp', 0, float('inf')),    # Default None (uses mast3r_conf_mode if two_confs=True)
#                  mast3r_depth_mode=('exp', -float('inf'), float('inf')), # Default depth mapping
#                  landscape_only=True               # Needed for transpose_to_landscape wrapper
                
#                 ):   
#         super(Reloc3rRelpose, self).__init__()


        
        
#         # patchify and positional embedding
#         self.patch_embed = ManyAR_PatchEmbed(img_size, patch_size, 3, enc_embed_dim)
#         self.pos_embed = pos_embed
#         self.enc_pos_embed = None  # nothing to add in the encoder with RoPE
#         self.dec_pos_embed = None  # nothing to add in the decoder with RoPE
#         if RoPE2D is None: raise ImportError("Cannot find cuRoPE2D, please install it following the README instructions")
#         freq = float(pos_embed[len('RoPE'):])
#         self.rope = RoPE2D(freq=freq)

#         # ViT encoder 
#         self.enc_depth = enc_depth
#         self.enc_embed_dim = enc_embed_dim
#         self.enc_blocks = nn.ModuleList([
#             Block(enc_embed_dim, enc_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, rope=self.rope)
#             for i in range(enc_depth)])
#         self.enc_norm = norm_layer(enc_embed_dim)

#         # ViT decoder
#         self.dec_depth = dec_depth
#         self.dec_embed_dim = dec_embed_dim
#         self.decoder_embed = nn.Linear(enc_embed_dim, dec_embed_dim, bias=True)  # transfer from encoder to decoder 
#         self.dec_blocks = nn.ModuleList([
#             DecoderBlock(dec_embed_dim, dec_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, norm_mem=norm_im2_in_dec, rope=self.rope)
#             for i in range(dec_depth)])
#         self.dec_norm = norm_layer(dec_embed_dim)

#         # pose regression head
#         self.pose_head = PoseHead(net=self)
#         self.head = transpose_to_landscape(self.pose_head, activate=True)


#         # --- Integrated MASt3R Heads (Frozen Part) ---
#         # Store MASt3R head related configs for the factory and potential postprocessing
#         self.img_size = img_size if isinstance(img_size, tuple) else (img_size, img_size)
#         #self.patch_size = patch_size # Needed indirectly via patch_embed
#         self.enc_num_heads = enc_num_heads
#         self.dec_num_heads = dec_num_heads



#         self.output_mode = mast3r_output_mode
#         self.head_type = mast3r_head_type
#         self.desc_mode = mast3r_desc_mode
#         self.two_confs = mast3r_two_confs
#         self.conf_mode = mast3r_conf_mode
#         self.desc_conf_mode = mast3r_desc_conf_mode 
#         self.depth_mode = mast3r_depth_mode # Factory expects net.depth_mode


#         # Instantiate MASt3R heads using their factory
#         # has_conf is needed by mast3r_head_factory. Pass the boolean bool(self.mast3r_conf_mode)
#         has_conf_bool = bool(mast3r_conf_mode)

#         self.mast3r_head1 = mast3r_head_factory(
#             head_type=mast3r_head_type,
#             output_mode=mast3r_output_mode,
#             net=self,
#             has_conf=has_conf_bool
#         )
#         self.mast3r_head2 = mast3r_head_factory(
#             head_type=mast3r_head_type,
#             output_mode=mast3r_output_mode,
#             net=self,
#             has_conf=has_conf_bool
#         )

#         # Wrap MASt3R heads with transpose_to_landscape
#         self.wrapped_mast3r_head1 = transpose_to_landscape(self.mast3r_head1, activate=landscape_only)
#         self.wrapped_mast3r_head2 = transpose_to_landscape(self.mast3r_head2, activate=landscape_only)

#         # ===== FAR-inspired Fusion Transformer =====
#         # Initialize FusionTransformer with decoder embedding dimension
#         self.fusion_transformer = FusionTransformer(
#             dim=dec_embed_dim,  # Use decoder embedding dimension
#             heads=4,            # 4 attention heads
#             depth=2,            # 2 transformer layers
#             mlp_ratio=4.0       # MLP expansion ratio
#         )

#         self.initialize_weights() 

#     def initialize_weights(self):
#         # patch embed 
#         self.patch_embed._init_weights()
#         # linears and layer norms
#         self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             # we use xavier_uniform following official JAX ViT:
#             torch.nn.init.xavier_uniform_(m.weight)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)

#     def freeze_encoder(self):
#         freeze_all_params([self.patch_embed, self.enc_blocks])

#     def freeze_desc(self):
#         #print("Freezing MASt3R Head parameters...")
#         # Freeze MASt3R Heads
#         freeze_all_params([self.mast3r_head1, self.mast3r_head2]) # Freeze the actual modules


#     def load_state_dict(self, ckpt, **kw):
#         return super().load_state_dict(ckpt, **kw)

#     def _encode_image(self, image, true_shape):
#         # embed the image into patches  (x has size B x Npatches x C)
#         x, pos = self.patch_embed(image, true_shape=true_shape)

#         # add positional embedding without cls token
#         assert self.enc_pos_embed is None

#         # now apply the transformer encoder and normalization
#         for blk in self.enc_blocks:
#             x = blk(x, pos)

#         x = self.enc_norm(x)
#         return x, pos, None

#     def _encode_image_pairs(self, img1, img2, true_shape1, true_shape2):
#         if img1.shape[-2:] == img2.shape[-2:]:
#             out, pos, _ = self._encode_image(torch.cat((img1, img2), dim=0),
#                                              torch.cat((true_shape1, true_shape2), dim=0))
#             out, out2 = out.chunk(2, dim=0)
#             pos, pos2 = pos.chunk(2, dim=0)
#         else:
#             out, pos, _ = self._encode_image(img1, true_shape1)
#             out2, pos2, _ = self._encode_image(img2, true_shape2)
#         return out, out2, pos, pos2

#     def _encoder(self, view1, view2):
#         img1 = view1['img']
#         img2 = view2['img']
#         B = img1.shape[0]
#         # Recover true_shape when available, otherwise assume that the img shape is the true one
#         shape1 = view1.get('true_shape', torch.tensor(img1.shape[-2:])[None].repeat(B, 1))
#         shape2 = view2.get('true_shape', torch.tensor(img2.shape[-2:])[None].repeat(B, 1))
#         # warning! maybe the images have different portrait/landscape orientations

#         feat1, feat2, pos1, pos2 = self._encode_image_pairs(img1, img2, shape1, shape2)

#         return (shape1, shape2), (feat1, feat2), (pos1, pos2)

#     def _decoder(self, f1, pos1, f2, pos2):
#         final_output = [(f1, f2)]  # before projection

#         # project to decoder dim
#         f1 = self.decoder_embed(f1)
#         f2 = self.decoder_embed(f2)

#         final_output.append((f1, f2))
#         for blk in self.dec_blocks:
#             # img1 side
#             f1, _ = blk(*final_output[-1][::+1], pos1, pos2)
#             # img2 side
#             f2, _ = blk(*final_output[-1][::-1], pos2, pos1)
#             # store the result
#             final_output.append((f1, f2))

#         # normalize last output
#         del final_output[1]  # duplicate with final_output[0]
#         final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))
#         return zip(*final_output)

#     def _downstream_head(self, decout, img_shape):
#         B, S, D = decout[-1].shape
#         return self.head(decout, img_shape)

#     # def forward(self, view1, view2):
#     #     """
#     #     Forward pass of Reloc3r model.
        
#     #     Returns:
#     #         output1: dict with 'pose' key containing T_C1_from_C2 (4x4 matrix)
#     #         output2: dict with 'pose' key containing T_C2_from_C1 (4x4 matrix)
#     #     """

#     #     (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encoder(view1, view2)  # B,S,D

#     #     dec1, dec2 = self._decoder(feat1, pos1, feat2, pos2)

#     #     dec1_float = [tok.float() for tok in dec1]
#     #     dec2_float = [tok.float() for tok in dec2]

#     #     with torch.cuda.amp.autocast(enabled=False):
#     #         pose1 = self._downstream_head([tok.float() for tok in dec1], shape1)  
#     #         pose2 = self._downstream_head([tok.float() for tok in dec2], shape2)  # relative camera pose from 2 to 1. 

#     def forward(self, view1, view2):
#         """
#         Forward pass of Reloc3r model.
        
#         Returns:
#             output1: dict with 'pose' key containing T_C2_from_C1 (4x4 matrix)
#             output2: dict with 'pose' key containing T_C1_from_C2 (4x4 matrix)
#         """

#         (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encoder(view1, view2)  # B,S,D

#         dec1, dec2 = self._decoder(feat1, pos1, feat2, pos2)

#         dec1_float = [tok.float() for tok in dec1]
#         dec2_float = [tok.float() for tok in dec2]

#         with torch.cuda.amp.autocast(enabled=False):
#             pose1 = self._downstream_head([tok.float() for tok in dec1], shape1)  
#             pose2 = self._downstream_head([tok.float() for tok in dec2], shape2)  # relative camera pose from 2 to 1.


    

#             # # ===== 新增：位姿正则化 =====  会造成computational问题
#             # # 确保位姿矩阵的数值稳定性
#             # for pose_dict in [pose1, pose2]:
#             #     if 'pose' in pose_dict:
#             #         pose = pose_dict['pose']
#             #         # 正交化旋转矩阵
#             #         R = pose[:, :3, :3]
#             #         U, S, V = torch.svd(R)
#             #         R_ortho = torch.matmul(U, V.transpose(-1, -2))
#             #         pose[:, :3, :3] = R_ortho
                    
#             #         # 限制平移范围
#             #         t = pose[:, :3, 3]
#             #         t_norm = t.norm(dim=-1, keepdim=True)
#             #         t_normalized = torch.where(t_norm > 10.0, 
#             #                                 t * 10.0 / t_norm.clamp(min=1e-6), 
#             #                                 t)
#             #         pose[:, :3, 3] = t_normalized


#                         # === 添加姿态检查 ===
#             # if not self.training:  # 只在推理时输出详细日志
#             #     print("\n=== RELOC3R POSE OUTPUT CHECK ===")
#             #     for i, (p1, p2) in enumerate([(pose1['pose'], pose2['pose'])]):
#             #         if i == 0 and p1.shape[0] > 0:  # 只检查第一个batch
#             #             # 检查pose1
#             #             R1 = p1[0, :3, :3]
#             #             t1 = p1[0, :3, 3]
#             #             det_R1 = torch.det(R1)
#             #             ortho_err1 = (R1 @ R1.T - torch.eye(3, device=R1.device)).abs().max()
                        
#             #             print(f"Pose1 (T_C1_from_C2):")
#             #             print(f"  - Rotation det: {det_R1:.4f} (should be ~1)")
#             #             print(f"  - Orthogonality error: {ortho_err1:.6f} (should be ~0)")
#             #             print(f"  - Translation norm: {t1.norm():.4f}")
                        
#             #             # 检查pose2
#             #             R2 = p2[0, :3, :3]
#             #             t2 = p2[0, :3, 3]
#             #             det_R2 = torch.det(R2)
#             #             ortho_err2 = (R2 @ R2.T - torch.eye(3, device=R2.device)).abs().max()
                        
#             #             print(f"Pose2 (T_C2_from_C1):")
#             #             print(f"  - Rotation det: {det_R2:.4f} (should be ~1)")
#             #             print(f"  - Orthogonality error: {ortho_err2:.6f} (should be ~0)")
#             #             print(f"  - Translation norm: {t2.norm():.4f}")
                        
#             #             # 检查循环一致性
#             #             cycle = p1[0] @ p2[0]
#             #             cycle_err = (cycle - torch.eye(4, device=cycle.device)).abs().max()
#             #             print(f"  - Cycle consistency error: {cycle_err:.6f} (should be ~0)")
#             #     print("=== END POSE CHECK ===\n")

#             mast3r_output1 = self.wrapped_mast3r_head1(dec1_float, shape1) # Returns {'pts3d': ..., 'conf': ..., 'desc': ..., ...}
#             mast3r_output2 = self.wrapped_mast3r_head2(dec2_float, shape2) # Returns similar dict

#         output1 = {**pose1, **mast3r_output1} # Combine pose and mast3r outputs for view 1
#         output2 = {**pose2, **mast3r_output2} # Combine pose and mast3r outputs for view 2
#         # === FIX: Swap the pose outputs to match expected convention ===
#         # The model predicts pose1 from dec1 (view1->view2 transform)
#         # But we need output1 to contain view2->view1 transform
#         # output1 = {**pose2, **mast3r_output1}  # pose2 contains T_C2_from_C1
#         # output2 = {**pose1, **mast3r_output2}  # pose1 contains T_C1_from_C2

#         # ========== 🔍 MODEL OUTPUT CHECK ==========
#         # print("\n=== MODEL OUTPUT CHECK ===")
#         # print(f"Model outputs pose directions:")
#         # print(f"output1['pose'] represents: T_?_from_? (shape: {output1['pose'].shape})")
#         # print(f"output2['pose'] represents: T_?_from_? (shape: {output2['pose'].shape})")

#         # 检查输出是否满足某种约束
#         cycle = output1['pose'] @ output2['pose']
#         cycle_error = (cycle - torch.eye(4, device=cycle.device)).abs().max()
#         #print(f"Cycle consistency error: {cycle_error:.4f}")

#         # 检查姿态的合理性
#         for i, (name, output) in enumerate([("output1", output1), ("output2", output2)]):
#             pose = output['pose']
#             R = pose[:, :3, :3]
#             t = pose[:, :3, 3]

#             # 检查旋转矩阵的正交性
#             should_be_I = torch.bmm(R, R.transpose(-1, -2))
#             ortho_error = (should_be_I - torch.eye(3, device=R.device)).abs().max()

#             # 检查行列式
#             det_R = torch.det(R)

#             # print(f"{name}:")
#             # print(f"  Rotation orthogonality error: {ortho_error:.6f}")
#             # print(f"  Rotation determinant: {det_R.mean():.6f} (should be ~1.0)")
#             # print(f"  Translation norm: {t.norm(dim=-1).mean():.6f}")

#         #print("=== END MODEL OUTPUT CHECK ===\n")

#         # ===== FAR-inspired Pose Fusion =====
#         # FAR模块应该在训练和推理时都运行
#         if 'desc' in output1 and 'desc' in output2:
#             # 提取描述子
#             desc1 = output1['desc']  # [B, H, W, D]
#             desc2 = output2['desc']  # [B, H, W, D]
            
#             B, H, W, D = desc1.shape
            
#             # 将描述子转换为序列格式用于FusionTransformer
#             desc1_flat = desc1.view(B, H*W, D)  # [B, N, D]
#             desc2_flat = desc2.view(B, H*W, D)  # [B, N, D]
            
#             # 为了效率，使用下采样（每4个点取1个）
#             stride = 4
#             desc1_sub = desc1_flat[:, ::stride, :]  # [B, N_sub, D]
#             desc2_sub = desc2_flat[:, ::stride, :]  # [B, N_sub, D]
            
#             # 运行FusionTransformer（训练和推理都运行）
#             alpha, w_i = self.fusion_transformer(desc1_sub, desc2_sub)
            
#             # 存储融合权重和对应关系权重
#             output1['fusion_alpha'] = alpha  # [B, 1]
#             output1['correspondence_weights'] = w_i  # [B, N_sub]
#             output2['fusion_alpha'] = alpha
#             output2['correspondence_weights'] = w_i
            
#             # 存储原始回归位姿用于loss计算
#             output1['pose_reg'] = output1['pose'].clone()
#             output2['pose_reg'] = output2['pose'].clone()
            
#         if not self.training and 'fusion_alpha' in output1:
#             # 在推理时应用位姿融合（只有在有fusion结果时才做）
#             alpha = output1['fusion_alpha']
#             w_i = output1['correspondence_weights']
            
#             # 应用位姿融合和增强RANSAC（使用实际对应点）
#             if 'desc' in output1 and 'desc' in output2:
#                 try:
#                     # Import the enhanced RANSAC and fusion functions
#                     from reloc3r.loss import enhanced_ransac, se3_interpolation
#                     from dust3r.utils.geometry import (
#                         depthmap_to_camera_coordinates_torch,
#                         sample_anchors_grid_torch,
#                         project_points_torch
#                     )
                    
#                     # Extract camera intrinsics and depth maps
#                     if ('camera_intrinsics' in view1 and 'camera_intrinsics' in view2 and 
#                         'depthmap' in view1):
                        
#                         intrinsics1 = view1['camera_intrinsics']  # [B, 3, 3]
#                         intrinsics2 = view2['camera_intrinsics']  # [B, 3, 3]
                        
#                         # Get depth maps
#                         gt_depthmap1 = view1['depthmap'].float()
#                         if gt_depthmap1.ndim == 4:
#                             gt_depthmap1 = gt_depthmap1.squeeze(1)
                        
#                         # Get pose predictions
#                         T_reg1 = output1['pose']  # [B, 4, 4]
#                         T_reg2 = output2['pose']  # [B, 4, 4]
                        
#                         # Generate real 3D-2D correspondences for each batch
#                         T_solver1_list = []
#                         T_solver2_list = []
#                         inliers1_list = []
#                         inliers2_list = []
                        
#                         for b in range(B):
#                             try:
#                                 # Calculate 3D points from depth map
#                                 pts3d_cam, valid_mask = depthmap_to_camera_coordinates_torch(
#                                     gt_depthmap1[b:b+1], intrinsics1[b:b+1]
#                                 )
                                
#                                 # Sample anchors (simplified sampling for inference)
#                                 H_depth, W_depth = gt_depthmap1.shape[-2:]
#                                 sampling_stride = max(8, H_depth // 32)  # Adaptive stride
                                
#                                 # Simple grid sampling instead of full sample_anchors_grid_torch
#                                 h_indices = torch.arange(0, H_depth, sampling_stride, device=device)
#                                 w_indices = torch.arange(0, W_depth, sampling_stride, device=device)
#                                 grid_h, grid_w = torch.meshgrid(h_indices, w_indices, indexing='ij')
                                
#                                 # Sample points
#                                 sample_indices = torch.stack([grid_h.flatten(), grid_w.flatten()], dim=1)
#                                 sample_indices = sample_indices[:min(100, len(sample_indices))]  # Limit to 100 points
                                
#                                 if len(sample_indices) < 6:  # Need at least 6 points for PnP
#                                     raise ValueError("Not enough sample points")
                                
#                                 # Extract 3D points and compute 2D projections
#                                 pts_3d = []
#                                 pts_2d = []
#                                 weights_sample = []
                                
#                                 for idx, (h_idx, w_idx) in enumerate(sample_indices):
#                                     if valid_mask[0, h_idx, w_idx]:  # Check validity
#                                         pt_3d = pts3d_cam[0, h_idx, w_idx]  # [3]
#                                         pts_3d.append(pt_3d)
                                        
#                                         # Compute 2D projection using current pose estimate
#                                         pt_3d_h = torch.cat([pt_3d, torch.ones(1, device=device)])
#                                         pt_proj_h = T_reg1[b] @ pt_3d_h
#                                         pt_proj_3d = pt_proj_h[:3]
                                        
#                                         if pt_proj_3d[2] > 0:  # In front of camera
#                                             pt_2d = (intrinsics2[b] @ pt_proj_3d)[:2] / pt_proj_3d[2]
#                                             pts_2d.append(pt_2d)
                                            
#                                             # Use correspondence weight if available
#                                             weight_idx = min(idx, w_i.shape[1] - 1)
#                                             weights_sample.append(w_i[b, weight_idx])
                                
#                                 if len(pts_3d) < 6:
#                                     raise ValueError("Not enough valid correspondences")
                                
#                                 pts_3d = torch.stack(pts_3d)  # [N, 3]
#                                 pts_2d = torch.stack(pts_2d)  # [N, 2]
#                                 weights_sample = torch.stack(weights_sample)  # [N]
                                
#                                 # Run enhanced RANSAC
#                                 T_solver1_b, inliers1_b = enhanced_ransac(
#                                     pts_3d, pts_2d, weights_sample,
#                                     T_reg1[b], intrinsics2[b], 
#                                     num_iterations=50, threshold=2.0
#                                 )
                                
#                                 # For T_solver2, use inverse relationship
#                                 T_solver2_b = torch.inverse(T_solver1_b)
#                                 inliers2_b = inliers1_b  # Same inliers for inverse
                                
#                                 T_solver1_list.append(T_solver1_b)
#                                 T_solver2_list.append(T_solver2_b)
#                                 inliers1_list.append(inliers1_b)
#                                 inliers2_list.append(inliers2_b)
                                
#                             except Exception as e:
#                                 # Fallback to regression pose for this batch item
#                                 T_solver1_list.append(T_reg1[b])
#                                 T_solver2_list.append(T_reg2[b])
#                                 inliers1_list.append(torch.ones(10, dtype=torch.bool, device=device))
#                                 inliers2_list.append(torch.ones(10, dtype=torch.bool, device=device))
                        
#                         # Stack results
#                         T_solver1 = torch.stack(T_solver1_list)  # [B, 4, 4]
#                         T_solver2 = torch.stack(T_solver2_list)  # [B, 4, 4]
                        
#                         # Apply SE(3) interpolation for each batch
#                         T_final1_list = []
#                         T_final2_list = []
                        
#                         for b in range(B):
#                             T_final1_b = se3_interpolation(alpha[b], T_reg1[b], T_solver1[b])
#                             T_final2_b = se3_interpolation(alpha[b], T_reg2[b], T_solver2[b])
#                             T_final1_list.append(T_final1_b)
#                             T_final2_list.append(T_final2_b)
                        
#                         T_final1 = torch.stack(T_final1_list)  # [B, 4, 4]
#                         T_final2 = torch.stack(T_final2_list)  # [B, 4, 4]
                        
#                         # Cycle consistency check for each batch
#                         cycle_errors = []
#                         for b in range(B):
#                             cycle = T_final1[b] @ T_final2[b]
#                             cycle_error = (cycle - torch.eye(4, device=device)).abs().max()
#                             cycle_errors.append(cycle_error)
                        
#                         cycle_errors = torch.stack(cycle_errors)
#                         good_cycle_mask = cycle_errors < 0.2
                        
#                         # Update poses where cycle consistency is good
#                         output1['pose'][good_cycle_mask] = T_final1[good_cycle_mask]
#                         output2['pose'][good_cycle_mask] = T_final2[good_cycle_mask]
                        
#                         # Store solver poses for debugging
#                         output1['pose_solver'] = T_solver1
#                         output2['pose_solver'] = T_solver2
#                         output1['cycle_errors'] = cycle_errors
#                         output2['cycle_errors'] = cycle_errors
                
#                 except Exception as e:
#                     # If fusion fails, keep original poses
#                     if hasattr(output1, 'pose') and hasattr(output2, 'pose'):
#                         output1['pose_solver'] = output1['pose'].clone()
#                         output2['pose_solver'] = output2['pose'].clone()

#         return output1, output2


# def setup_reloc3r_relpose_model(model_args, device):
#     # Parse model arguments and create model instance
#     model = eval(model_args)
#     model.to(device)
#     model.eval()
#     print('Model created: ', model_args)
#     return model


# @torch.no_grad()
# def inference_relpose(batch, model, device, use_amp=False): 
#     # to device. 
#     for view in batch:
#         for name in 'img camera_intrinsics camera_pose'.split():  
#             if name not in view:
#                 continue
#             view[name] = view[name].to(device, non_blocking=True)
#     # forward. 
#     view1, view2 = batch
#     with torch.cuda.amp.autocast(enabled=bool(use_amp)):
#         _, pose2 = model(view1, view2)
#     pose2to1 = pose2["pose"]
#     return pose2to1





from copy import deepcopy
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12
from functools import partial
import reloc3r.utils.path_to_croco
from reloc3r.patch_embed import ManyAR_PatchEmbed
from models.pos_embed import RoPE2D 
from models.blocks import Block, DecoderBlock
from reloc3r.pose_head import PoseHead
from reloc3r.utils.misc import freeze_all_params, transpose_to_landscape
from pdb import set_trace as bb
from huggingface_hub import PyTorchModelHubMixin
from mast3r.catmlp_dpt_head import mast3r_head_factory
#import mast3r.utils.path_to_dust3r # noqa

# parts of the code adapted from 
# 'https://github.com/naver/croco/blob/743ee71a2a9bf57cea6832a9064a70a0597fcfcb/models/croco.py#L21'
# 'https://github.com/naver/dust3r/blob/c9e9336a6ba7c1f1873f9295852cea6dffaf770d/dust3r/model.py#L46'

# ===== FAR-inspired Correspondence-Aware Transformer =====
class FusionTransformer(nn.Module):
    """
    FAR-inspired Correspondence-Aware Transformer for generating fusion weights.
    Based on LocalFeatureTransformerRegressor from FAR implementation.
    """
    def __init__(self, dim=256, heads=4, depth=2, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.depth = depth
        
        # Multi-layer transformer blocks (inspired by FAR CrossAttention)
        self.transformer_blocks = nn.ModuleList([
            Block(dim, heads, mlp_ratio=mlp_ratio, qkv_bias=True, 
                  norm_layer=nn.LayerNorm, rope=None)
            for _ in range(depth)
        ])
        
        # Feature projection for correspondence embeddings (descriptor_dim * 2 -> dim)
        # Use 24*2=48 as input dimension to match the desc24 configuration
        self.feature_proj = nn.Linear(24 * 2, dim)
        
        # Alpha (fusion weight) prediction head
        self.alpha_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Correspondence weight prediction head
        self.correspondence_weight_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, desc1, desc2):
        """
        Args:
            desc1: Descriptor from view1 [B, N, D]
            desc2: Descriptor from view2 [B, N, D]
        Returns:
            alpha: Global fusion weight [B, 1]
            w_i: Per-correspondence weights [B, N]
        """
        B, N, D = desc1.shape
        
        # Concatenate descriptors to form correspondence embeddings
        correspondence_emb = torch.cat([desc1, desc2], dim=-1)  # [B, N, 2*D]
        
        # Ensure descriptor dimensions match expected input
        if correspondence_emb.shape[-1] != self.feature_proj.in_features:
            raise ValueError(f"Descriptor dimension mismatch: got {D} dims, expected {self.feature_proj.in_features//2} dims. "
                           f"Check mast3r_output_mode configuration.")
        
        # Project to transformer dimension
        x = self.feature_proj(correspondence_emb)  # [B, N, dim]
        
        # Apply transformer blocks
        for block in self.transformer_blocks:
            x = block(x, x)  # [B, N, dim] - pass x as both input and position
        
        # Global pooling for alpha prediction
        x_global = x.mean(dim=1)  # [B, dim]
        alpha = self.alpha_head(x_global)  # [B, 1]
        
        # Per-correspondence weights
        w_i_logits = self.correspondence_weight_head(x).squeeze(-1)  # [B, N]
        w_i = F.softmax(w_i_logits, dim=-1)  # [B, N]
        
        return alpha, w_i
class Reloc3rRelpose(nn.Module, PyTorchModelHubMixin):
    def __init__(self,
                 img_size=512,          # input image size
                 patch_size=16,         # patch_size 
                 enc_embed_dim=1024,    # encoder feature dimension
                 enc_depth=24,          # encoder depth 
                 enc_num_heads=16,      # encoder number of heads in the transformer block 
                 dec_embed_dim=768,     # decoder feature dimension 
                 dec_depth=12,          # decoder depth 
                 dec_num_heads=12,      # decoder number of heads in the transformer block 
                 mlp_ratio=4,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 norm_im2_in_dec=True,  # whether to apply normalization of the 'memory' = (second image) in the decoder 
                 pos_embed='RoPE100',   # positional embedding (either cosine or RoPE100)
                
                 # --- MASt3r Head Specific Args (set to MASt3R defaults) ---
                 mast3r_output_mode='pts3d+desc24', # Default MASt3R outputs pts3d and 32-dim desc, can use 32
                 mast3r_head_type='catmlp+dpt',    # Default MASt3R head type
                 mast3r_desc_mode=('norm'),        # Default descriptor normalization
                 mast3r_two_confs=True,           # Default single confidence map for both
                 mast3r_conf_mode=('exp', 1, float('inf')), # Default confidence mapping
                 mast3r_desc_conf_mode=('exp', 0, float('inf')),    # Default None (uses mast3r_conf_mode if two_confs=True)
                 mast3r_depth_mode=('exp', -float('inf'), float('inf')), # Default depth mapping
                 landscape_only=True               # Needed for transpose_to_landscape wrapper
                
                ):   
        super(Reloc3rRelpose, self).__init__()


        
        
        # patchify and positional embedding
        self.patch_embed = ManyAR_PatchEmbed(img_size, patch_size, 3, enc_embed_dim)
        self.pos_embed = pos_embed
        self.enc_pos_embed = None  # nothing to add in the encoder with RoPE
        self.dec_pos_embed = None  # nothing to add in the decoder with RoPE
        if RoPE2D is None: raise ImportError("Cannot find cuRoPE2D, please install it following the README instructions")
        freq = float(pos_embed[len('RoPE'):])
        self.rope = RoPE2D(freq=freq)

        # ViT encoder 
        self.enc_depth = enc_depth
        self.enc_embed_dim = enc_embed_dim
        self.enc_blocks = nn.ModuleList([
            Block(enc_embed_dim, enc_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, rope=self.rope)
            for i in range(enc_depth)])
        self.enc_norm = norm_layer(enc_embed_dim)

        # ViT decoder — ASYMMETRIC like MASt3R: dec_blocks for view1 branch, dec_blocks2 for view2.
        # The two ModuleLists hold independent weights; MASt3R was trained with this asymmetry
        # and the descriptor heads (downstream_head1/2) rely on it. Reloc3r originally shared one
        # decoder for both branches — that graft is what destroyed descriptor matching.
        # NB: dec_norm is shared between both branches (matches MASt3R/dust3r exactly).
        self.dec_depth = dec_depth
        self.dec_embed_dim = dec_embed_dim
        self.decoder_embed = nn.Linear(enc_embed_dim, dec_embed_dim, bias=True)  # transfer from encoder to decoder
        self.dec_blocks = nn.ModuleList([
            DecoderBlock(dec_embed_dim, dec_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, norm_mem=norm_im2_in_dec, rope=self.rope)
            for i in range(dec_depth)])
        self.dec_blocks2 = nn.ModuleList([
            DecoderBlock(dec_embed_dim, dec_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, norm_mem=norm_im2_in_dec, rope=self.rope)
            for i in range(dec_depth)])
        self.dec_norm = norm_layer(dec_embed_dim)

        # pose regression head
        self.pose_head = PoseHead(net=self)
        self.head = transpose_to_landscape(self.pose_head, activate=True)


        # --- Integrated MASt3R Heads (Frozen Part) ---
        # Store MASt3R head related configs for the factory and potential postprocessing
        self.img_size = img_size if isinstance(img_size, tuple) else (img_size, img_size)
        #self.patch_size = patch_size # Needed indirectly via patch_embed
        self.enc_num_heads = enc_num_heads
        self.dec_num_heads = dec_num_heads



        self.output_mode = mast3r_output_mode
        self.head_type = mast3r_head_type
        self.desc_mode = mast3r_desc_mode
        self.two_confs = mast3r_two_confs
        self.conf_mode = mast3r_conf_mode
        self.desc_conf_mode = mast3r_desc_conf_mode 
        self.depth_mode = mast3r_depth_mode # Factory expects net.depth_mode


        # Instantiate MASt3R heads using their factory
        # has_conf is needed by mast3r_head_factory. Pass the boolean bool(self.mast3r_conf_mode)
        has_conf_bool = bool(mast3r_conf_mode)

        # TWO independent frozen MASt3R descriptor heads, matching MASt3R's asymmetric
        # downstream_head1 / downstream_head2. desc_head1 is applied to dec_blocks branch
        # output, desc_head2 to dec_blocks2 branch output. Loaded from MASt3R checkpoint
        # (see train.py: downstream_head1->desc_head1, downstream_head2->desc_head2) and
        # FROZEN during training — they act as the descriptor ruler. desc loss pulls the
        # trainable decoders toward features that match the frozen heads' descriptor space.
        self.desc_head1 = mast3r_head_factory(
            head_type=mast3r_head_type,
            output_mode=mast3r_output_mode,
            net=self,
            has_conf=has_conf_bool
        )
        self.desc_head2 = mast3r_head_factory(
            head_type=mast3r_head_type,
            output_mode=mast3r_output_mode,
            net=self,
            has_conf=has_conf_bool
        )

        # Wrap with transpose_to_landscape (matches MASt3R head1 / head2)
        self.wrapped_desc_head1 = transpose_to_landscape(self.desc_head1, activate=landscape_only)
        self.wrapped_desc_head2 = transpose_to_landscape(self.desc_head2, activate=landscape_only)

        # ===== FAR-inspired Fusion Transformer =====
        # Initialize FusionTransformer with decoder embedding dimension
        self.fusion_transformer = FusionTransformer(
            dim=dec_embed_dim,  # Use decoder embedding dimension
            heads=4,            # 4 attention heads
            depth=2,            # 2 transformer layers
            mlp_ratio=4.0       # MLP expansion ratio
        )

        self.initialize_weights() 

    def initialize_weights(self):
        # patch embed 
        self.patch_embed._init_weights()
        # linears and layer norms
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def freeze_encoder(self):
        freeze_all_params([self.patch_embed, self.enc_blocks])

    def freeze_desc(self):
        # Freeze BOTH MASt3R descriptor heads — they are rulers, not trainable.
        # decoder (dec_blocks / dec_blocks2) stays trainable so desc loss can pull
        # the shared backbone features toward the frozen descriptor space.
        freeze_all_params([self.desc_head1, self.desc_head2])


    def load_state_dict(self, ckpt, **kw):
        return super().load_state_dict(ckpt, **kw)

    def _encode_image(self, image, true_shape):
        # embed the image into patches  (x has size B x Npatches x C)
        x, pos = self.patch_embed(image, true_shape=true_shape)

        # add positional embedding without cls token
        assert self.enc_pos_embed is None

        # now apply the transformer encoder and normalization
        for blk in self.enc_blocks:
            x = blk(x, pos)

        x = self.enc_norm(x)
        return x, pos, None

    def _encode_image_pairs(self, img1, img2, true_shape1, true_shape2):
        if img1.shape[-2:] == img2.shape[-2:]:
            out, pos, _ = self._encode_image(torch.cat((img1, img2), dim=0),
                                             torch.cat((true_shape1, true_shape2), dim=0))
            out, out2 = out.chunk(2, dim=0)
            pos, pos2 = pos.chunk(2, dim=0)
        else:
            out, pos, _ = self._encode_image(img1, true_shape1)
            out2, pos2, _ = self._encode_image(img2, true_shape2)
        return out, out2, pos, pos2

    def _encoder(self, view1, view2):
        img1 = view1['img']
        img2 = view2['img']
        B = img1.shape[0]
        # Recover true_shape when available, otherwise assume that the img shape is the true one
        shape1 = view1.get('true_shape', torch.tensor(img1.shape[-2:])[None].repeat(B, 1))
        shape2 = view2.get('true_shape', torch.tensor(img2.shape[-2:])[None].repeat(B, 1))
        # warning! maybe the images have different portrait/landscape orientations

        feat1, feat2, pos1, pos2 = self._encode_image_pairs(img1, img2, shape1, shape2)

        return (shape1, shape2), (feat1, feat2), (pos1, pos2)

    def _decoder(self, f1, pos1, f2, pos2):
        # Asymmetric decoder, mirrors MASt3R/dust3r AsymmetricCroCo3DStereo._decoder.
        # Branch 1 uses dec_blocks + dec_norm, branch 2 uses dec_blocks2 + dec_norm2.
        final_output = [(f1, f2)]  # before projection

        # project to decoder dim
        f1 = self.decoder_embed(f1)
        f2 = self.decoder_embed(f2)

        final_output.append((f1, f2))
        for blk1, blk2 in zip(self.dec_blocks, self.dec_blocks2):
            # img1 side
            f1, _ = blk1(*final_output[-1][::+1], pos1, pos2)
            # img2 side
            f2, _ = blk2(*final_output[-1][::-1], pos2, pos1)
            # store the result
            final_output.append((f1, f2))

        # normalize last output (shared dec_norm for both branches, matches MASt3R/dust3r)
        del final_output[1]  # duplicate with final_output[0]
        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))
        return zip(*final_output)

    def _downstream_head(self, decout, img_shape):
        B, S, D = decout[-1].shape
        return self.head(decout, img_shape)

    # def forward(self, view1, view2):
    #     """
    #     Forward pass of Reloc3r model.
        
    #     Returns:
    #         output1: dict with 'pose' key containing T_C1_from_C2 (4x4 matrix)
    #         output2: dict with 'pose' key containing T_C2_from_C1 (4x4 matrix)
    #     """

    #     (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encoder(view1, view2)  # B,S,D

    #     dec1, dec2 = self._decoder(feat1, pos1, feat2, pos2)

    #     dec1_float = [tok.float() for tok in dec1]
    #     dec2_float = [tok.float() for tok in dec2]

    #     with torch.cuda.amp.autocast(enabled=False):
    #         pose1 = self._downstream_head([tok.float() for tok in dec1], shape1)  
    #         pose2 = self._downstream_head([tok.float() for tok in dec2], shape2)  # relative camera pose from 2 to 1. 

    def forward(self, view1, view2):
        """
        Forward pass of Reloc3r model.
        
        Returns:
            output1: dict with 'pose' key containing T_C2_from_C1 (4x4 matrix)
            output2: dict with 'pose' key containing T_C1_from_C2 (4x4 matrix)
        """

        (shape1, shape2), (feat1, feat2), (pos1, pos2) = self._encoder(view1, view2)  # B,S,D

        dec1, dec2 = self._decoder(feat1, pos1, feat2, pos2)

        dec1_float = [tok.float() for tok in dec1]
        dec2_float = [tok.float() for tok in dec2]

        with torch.amp.autocast('cuda', enabled=False):
            pose1 = self._downstream_head([tok.float() for tok in dec1], shape1)  
            pose2 = self._downstream_head([tok.float() for tok in dec2], shape2)  # relative camera pose from 2 to 1.


    

            # # ===== 新增：位姿正则化 =====  会造成computational问题
            # # 确保位姿矩阵的数值稳定性
            # for pose_dict in [pose1, pose2]:
            #     if 'pose' in pose_dict:
            #         pose = pose_dict['pose']
            #         # 正交化旋转矩阵
            #         R = pose[:, :3, :3]
            #         U, S, V = torch.svd(R)
            #         R_ortho = torch.matmul(U, V.transpose(-1, -2))
            #         pose[:, :3, :3] = R_ortho
                    
            #         # 限制平移范围
            #         t = pose[:, :3, 3]
            #         t_norm = t.norm(dim=-1, keepdim=True)
            #         t_normalized = torch.where(t_norm > 10.0, 
            #                                 t * 10.0 / t_norm.clamp(min=1e-6), 
            #                                 t)
            #         pose[:, :3, 3] = t_normalized


                        # === 添加姿态检查 ===
            # if not self.training:  # 只在推理时输出详细日志
            #     print("\n=== RELOC3R POSE OUTPUT CHECK ===")
            #     for i, (p1, p2) in enumerate([(pose1['pose'], pose2['pose'])]):
            #         if i == 0 and p1.shape[0] > 0:  # 只检查第一个batch
            #             # 检查pose1
            #             R1 = p1[0, :3, :3]
            #             t1 = p1[0, :3, 3]
            #             det_R1 = torch.det(R1)
            #             ortho_err1 = (R1 @ R1.T - torch.eye(3, device=R1.device)).abs().max()
                        
            #             print(f"Pose1 (T_C1_from_C2):")
            #             print(f"  - Rotation det: {det_R1:.4f} (should be ~1)")
            #             print(f"  - Orthogonality error: {ortho_err1:.6f} (should be ~0)")
            #             print(f"  - Translation norm: {t1.norm():.4f}")
                        
            #             # 检查pose2
            #             R2 = p2[0, :3, :3]
            #             t2 = p2[0, :3, 3]
            #             det_R2 = torch.det(R2)
            #             ortho_err2 = (R2 @ R2.T - torch.eye(3, device=R2.device)).abs().max()
                        
            #             print(f"Pose2 (T_C2_from_C1):")
            #             print(f"  - Rotation det: {det_R2:.4f} (should be ~1)")
            #             print(f"  - Orthogonality error: {ortho_err2:.6f} (should be ~0)")
            #             print(f"  - Translation norm: {t2.norm():.4f}")
                        
            #             # 检查循环一致性
            #             cycle = p1[0] @ p2[0]
            #             cycle_err = (cycle - torch.eye(4, device=cycle.device)).abs().max()
            #             print(f"  - Cycle consistency error: {cycle_err:.6f} (should be ~0)")
            #     print("=== END POSE CHECK ===\n")

            # Asymmetric: desc_head1 reads dec_blocks output, desc_head2 reads dec_blocks2 output.
            # Both heads frozen — they are the descriptor ruler used by desc loss in training.
            # 推理时不需要 descriptor (eval 只取 pose_head 输出), 跳过这两个 head 节省计算 ->
            # 推理图 = encoder + decoder + pose_head, 与 vanilla reloc3r pose 路径完全等价.
            if self.training:
                mast3r_output1 = self.wrapped_desc_head1(dec1_float, shape1) # {'pts3d','conf','desc','desc_conf'}
                mast3r_output2 = self.wrapped_desc_head2(dec2_float, shape2)
            else:
                mast3r_output1 = {}
                mast3r_output2 = {}

        output1 = {**pose1, **mast3r_output1} # Combine pose and mast3r outputs for view 1
        output2 = {**pose2, **mast3r_output2} # Combine pose and mast3r outputs for view 2
        # === FIX: Swap the pose outputs to match expected convention ===
        # The model predicts pose1 from dec1 (view1->view2 transform)
        # But we need output1 to contain view2->view1 transform
        # output1 = {**pose2, **mast3r_output1}  # pose2 contains T_C2_from_C1
        # output2 = {**pose1, **mast3r_output2}  # pose1 contains T_C1_from_C2

        # ========== 🔍 MODEL OUTPUT CHECK ==========
        # print("\n=== MODEL OUTPUT CHECK ===")
        # print(f"Model outputs pose directions:")
        # print(f"output1['pose'] represents: T_?_from_? (shape: {output1['pose'].shape})")
        # print(f"output2['pose'] represents: T_?_from_? (shape: {output2['pose'].shape})")

        # 检查输出是否满足某种约束
        cycle = output1['pose'] @ output2['pose']
        cycle_error = (cycle - torch.eye(4, device=cycle.device)).abs().max()
        #print(f"Cycle consistency error: {cycle_error:.4f}")

        # 检查姿态的合理性
        for i, (name, output) in enumerate([("output1", output1), ("output2", output2)]):
            pose = output['pose']
            R = pose[:, :3, :3]
            t = pose[:, :3, 3]

            # 检查旋转矩阵的正交性
            should_be_I = torch.bmm(R, R.transpose(-1, -2))
            ortho_error = (should_be_I - torch.eye(3, device=R.device)).abs().max()

            # 检查行列式
            det_R = torch.det(R)

            # print(f"{name}:")
            # print(f"  Rotation orthogonality error: {ortho_error:.6f}")
            # print(f"  Rotation determinant: {det_R.mean():.6f} (should be ~1.0)")
            # print(f"  Translation norm: {t.norm(dim=-1).mean():.6f}")

        #print("=== END MODEL OUTPUT CHECK ===\n")

        # ===== FAR-inspired Pose Fusion =====
        # DESC_ONLY / PDC / NO_FUSION 任一开关下跳过 FusionTransformer —— 它的输出只喂
        # far_loss; 当那个 loss 权重为 0 时 FusionTransformer 是纯浪费 (~49k token O(N^2) 自注意力).
        # 推理时也跳过 -> 配合 desc head 的 if self.training, 推理路径完全等于 vanilla pose-only.
        _skip_fusion = (os.environ.get("RELOC3R_DESC_ONLY", "0") == "1" or
                        os.environ.get("RELOC3R_PDC", "0") == "1" or
                        os.environ.get("RELOC3R_NO_FUSION", "0") == "1")
        if self.training and not _skip_fusion and 'desc' in output1 and 'desc' in output2:
            # 提取描述子
            desc1 = output1['desc']  # [B, H, W, D]
            desc2 = output2['desc']  # [B, H, W, D]
            
            B, H, W, D = desc1.shape
            
            # 将描述子转换为序列格式用于FusionTransformer
            desc1_flat = desc1.reshape(B, H * W, D)  # [B, N, D]
            desc2_flat = desc2.reshape(B, H * W, D)  # [B, N, D]
            
            # 为了效率，使用下采样（每4个点取1个）
            stride = 4
            desc1_sub = desc1_flat[:, ::stride, :]  # [B, N_sub, D]
            desc2_sub = desc2_flat[:, ::stride, :]  # [B, N_sub, D]
            
            # 运行FusionTransformer（训练和推理都运行）
            alpha, w_i = self.fusion_transformer(desc1_sub, desc2_sub)
            
            # 存储融合权重和对应关系权重
            output1['fusion_alpha'] = alpha  # [B, 1]
            output1['correspondence_weights'] = w_i  # [B, N_sub]
            output2['fusion_alpha'] = alpha
            output2['correspondence_weights'] = w_i
            
            # 存储原始回归位姿用于loss计算
            output1['pose_reg'] = output1['pose'].clone()
            output2['pose_reg'] = output2['pose'].clone()
            
        if not self.training and 'fusion_alpha' in output1:
            # 在推理时应用位姿融合（只有在有fusion结果时才做）
            alpha = output1['fusion_alpha']
            w_i = output1['correspondence_weights']
            
            # 应用位姿融合和增强RANSAC（使用实际对应点）
            if 'desc' in output1 and 'desc' in output2:
                try:
                    # Import the enhanced RANSAC and fusion functions
                    from reloc3r.loss import enhanced_ransac, se3_interpolation
                    from dust3r.utils.geometry import (
                        depthmap_to_camera_coordinates_torch,
                        sample_anchors_grid_torch,
                        project_points_torch
                    )
                    
                    # Extract camera intrinsics and depth maps
                    if ('camera_intrinsics' in view1 and 'camera_intrinsics' in view2 and 
                        'depthmap' in view1):
                        
                        intrinsics1 = view1['camera_intrinsics']  # [B, 3, 3]
                        intrinsics2 = view2['camera_intrinsics']  # [B, 3, 3]
                        
                        # Get depth maps
                        gt_depthmap1 = view1['depthmap'].float()
                        if gt_depthmap1.ndim == 4:
                            gt_depthmap1 = gt_depthmap1.squeeze(1)
                        
                        # Get pose predictions
                        T_reg1 = output1['pose']  # [B, 4, 4]
                        T_reg2 = output2['pose']  # [B, 4, 4]
                        
                        # Generate real 3D-2D correspondences for each batch
                        T_solver1_list = []
                        T_solver2_list = []
                        inliers1_list = []
                        inliers2_list = []
                        
                        for b in range(B):
                            try:
                                # Calculate 3D points from depth map
                                pts3d_cam, valid_mask = depthmap_to_camera_coordinates_torch(
                                    gt_depthmap1[b:b+1], intrinsics1[b:b+1]
                                )
                                
                                # Sample anchors (simplified sampling for inference)
                                H_depth, W_depth = gt_depthmap1.shape[-2:]
                                sampling_stride = max(8, H_depth // 32)  # Adaptive stride
                                
                                # Simple grid sampling instead of full sample_anchors_grid_torch
                                h_indices = torch.arange(0, H_depth, sampling_stride, device=device)
                                w_indices = torch.arange(0, W_depth, sampling_stride, device=device)
                                grid_h, grid_w = torch.meshgrid(h_indices, w_indices, indexing='ij')
                                
                                # Sample points
                                sample_indices = torch.stack([grid_h.flatten(), grid_w.flatten()], dim=1)
                                sample_indices = sample_indices[:min(100, len(sample_indices))]  # Limit to 100 points
                                
                                if len(sample_indices) < 6:  # Need at least 6 points for PnP
                                    raise ValueError("Not enough sample points")
                                
                                # Extract 3D points and compute 2D projections
                                pts_3d = []
                                pts_2d = []
                                weights_sample = []
                                
                                for idx, (h_idx, w_idx) in enumerate(sample_indices):
                                    if valid_mask[0, h_idx, w_idx]:  # Check validity
                                        pt_3d = pts3d_cam[0, h_idx, w_idx]  # [3]
                                        pts_3d.append(pt_3d)
                                        
                                        # Compute 2D projection using current pose estimate
                                        pt_3d_h = torch.cat([pt_3d, torch.ones(1, device=device)])
                                        pt_proj_h = T_reg1[b] @ pt_3d_h
                                        pt_proj_3d = pt_proj_h[:3]
                                        
                                        if pt_proj_3d[2] > 0:  # In front of camera
                                            pt_2d = (intrinsics2[b] @ pt_proj_3d)[:2] / pt_proj_3d[2]
                                            pts_2d.append(pt_2d)
                                            
                                            # Use correspondence weight if available
                                            weight_idx = min(idx, w_i.shape[1] - 1)
                                            weights_sample.append(w_i[b, weight_idx])
                                
                                if len(pts_3d) < 6:
                                    raise ValueError("Not enough valid correspondences")
                                
                                pts_3d = torch.stack(pts_3d)  # [N, 3]
                                pts_2d = torch.stack(pts_2d)  # [N, 2]
                                weights_sample = torch.stack(weights_sample)  # [N]
                                
                                # Run enhanced RANSAC
                                T_solver1_b, inliers1_b = enhanced_ransac(
                                    pts_3d, pts_2d, weights_sample,
                                    T_reg1[b], intrinsics2[b], 
                                    num_iterations=50, threshold=2.0
                                )
                                
                                # For T_solver2, use inverse relationship
                                T_solver2_b = torch.inverse(T_solver1_b)
                                inliers2_b = inliers1_b  # Same inliers for inverse
                                
                                T_solver1_list.append(T_solver1_b)
                                T_solver2_list.append(T_solver2_b)
                                inliers1_list.append(inliers1_b)
                                inliers2_list.append(inliers2_b)
                                
                            except Exception as e:
                                # Fallback to regression pose for this batch item
                                T_solver1_list.append(T_reg1[b])
                                T_solver2_list.append(T_reg2[b])
                                inliers1_list.append(torch.ones(10, dtype=torch.bool, device=device))
                                inliers2_list.append(torch.ones(10, dtype=torch.bool, device=device))
                        
                        # Stack results
                        T_solver1 = torch.stack(T_solver1_list)  # [B, 4, 4]
                        T_solver2 = torch.stack(T_solver2_list)  # [B, 4, 4]
                        
                        # Apply SE(3) interpolation for each batch
                        T_final1_list = []
                        T_final2_list = []
                        
                        for b in range(B):
                            T_final1_b = se3_interpolation(alpha[b], T_reg1[b], T_solver1[b])
                            T_final2_b = se3_interpolation(alpha[b], T_reg2[b], T_solver2[b])
                            T_final1_list.append(T_final1_b)
                            T_final2_list.append(T_final2_b)
                        
                        T_final1 = torch.stack(T_final1_list)  # [B, 4, 4]
                        T_final2 = torch.stack(T_final2_list)  # [B, 4, 4]
                        
                        # Cycle consistency check for each batch
                        cycle_errors = []
                        for b in range(B):
                            cycle = T_final1[b] @ T_final2[b]
                            cycle_error = (cycle - torch.eye(4, device=device)).abs().max()
                            cycle_errors.append(cycle_error)
                        
                        cycle_errors = torch.stack(cycle_errors)
                        good_cycle_mask = cycle_errors < 0.2
                        
                        # Update poses where cycle consistency is good
                        output1['pose'][good_cycle_mask] = T_final1[good_cycle_mask]
                        output2['pose'][good_cycle_mask] = T_final2[good_cycle_mask]
                        
                        # Store solver poses for debugging
                        output1['pose_solver'] = T_solver1
                        output2['pose_solver'] = T_solver2
                        output1['cycle_errors'] = cycle_errors
                        output2['cycle_errors'] = cycle_errors
                
                except Exception as e:
                    # If fusion fails, keep original poses
                    if hasattr(output1, 'pose') and hasattr(output2, 'pose'):
                        output1['pose_solver'] = output1['pose'].clone()
                        output2['pose_solver'] = output2['pose'].clone()

        return output1, output2


def setup_reloc3r_relpose_model(model_args, device):
    # Parse model arguments and create model instance
    model = eval(model_args)
    model.to(device)
    model.eval()
    print('Model created: ', model_args)
    return model


@torch.no_grad()
def inference_relpose(batch, model, device, use_amp=False): 
    # to device. 
    for view in batch:
        for name in 'img camera_intrinsics camera_pose'.split():  
            if name not in view:
                continue
            view[name] = view[name].to(device, non_blocking=True)
    # forward. 
    view1, view2 = batch
    with torch.amp.autocast('cuda', enabled=bool(use_amp)):
        _, pose2 = model(view1, view2)
    pose2to1 = pose2["pose"]
    return pose2to1


