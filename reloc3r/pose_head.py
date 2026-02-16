# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# import copy
# from pdb import set_trace as bb

# # Assuming these imports are correctly set up based on your project structure
# import reloc3r.utils.path_to_croco
# from models.blocks import PatchEmbed, Mlp # Need Mlp for the descriptor head
# from models.pos_embed import RoPE2D
# from models.blocks import Block, DecoderBlock

# # --- Keep the ResConvBlock definition as it is ---
# class ResConvBlock(nn.Module):
#     """
#     1x1 convolution residual block
#     """
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.head_skip = nn.Identity() if self.in_channels == self.out_channels else nn.Conv2d(self.in_channels, self.out_channels, 1, 1, 0)
#         self.res_conv1 = nn.Conv2d(self.in_channels, self.out_channels, 1, 1, 0)
#         self.res_conv2 = nn.Conv2d(self.out_channels, self.out_channels, 1, 1, 0)
#         self.res_conv3 = nn.Conv2d(self.out_channels, self.out_channels, 1, 1, 0)

#     def forward(self, res):
#         x = F.relu(self.res_conv1(res))
#         x = F.relu(self.res_conv2(x))
#         x = F.relu(self.res_conv3(x))
#         res = self.head_skip(res) + x
#         return res

# # --- Define the NEW PoseAndDescriptorHead ---
# class PoseAndDescriptorHead(nn.Module):
#     """
#     Combined head for predicting both relative pose and dense descriptors.
#     """
#     def __init__(self,
#                  net,                     # Reference to the main network for config
#                  num_resconv_block=2,
#                  rot_representation='9D',
#                  desc_dim=32,             # Dimension of the local descriptors
#                  desc_hidden_factor=4.,   # Hidden dim factor for descriptor MLP
#                  predict_desc_conf=False): # Whether to predict separate conf for desc
#         super().__init__()
#         self.patch_size = net.patch_embed.patch_size[0]
#         self.num_resconv_block = num_resconv_block
#         self.rot_representation = rot_representation
#         self.desc_dim = desc_dim
#         self.predict_desc_conf = predict_desc_conf
#         self.desc_conf_dim = 1 if predict_desc_conf else 0

#         # === Pose Regression Path (mostly from original PoseHead) ===
#         pose_feat_dim = 4 * self.patch_size**2 # Intermediate feature dim for pose
#         self.proj_pose = nn.Linear(net.dec_embed_dim, pose_feat_dim)
#         self.res_conv = nn.ModuleList([copy.deepcopy(ResConvBlock(pose_feat_dim, pose_feat_dim))
#             for _ in range(self.num_resconv_block)])
#         self.avgpool = nn.AdaptiveAvgPool2d(1)
#         self.more_mlps = nn.Sequential(
#             nn.Linear(pose_feat_dim, pose_feat_dim),
#             nn.ReLU(),
#             nn.Linear(pose_feat_dim, pose_feat_dim),
#             nn.ReLU()
#         )
#         self.fc_t = nn.Linear(pose_feat_dim, 3)
#         if self.rot_representation == '9D':
#             self.fc_rot = nn.Linear(pose_feat_dim, 9)
#         else:
#             self.fc_rot = nn.Linear(pose_feat_dim, 6) # Assuming 6D otherwise

#         # === Descriptor Regression Path (inspired by MASt3R) ===
#         # Input dimension: Concatenated Encoder + Decoder features
#         desc_input_dim = net.enc_embed_dim + net.dec_embed_dim
#         desc_mlp_output_dim = (self.desc_dim + self.desc_conf_dim) * self.patch_size**2
#         self.desc_mlp = Mlp(in_features=desc_input_dim,
#                             hidden_features=int(desc_hidden_factor * desc_input_dim),
#                             out_features=desc_mlp_output_dim)

#     # --- Keep helper functions for pose conversion ---
#     def svd_orthogonalize(self, m):
#         # (Same as original PoseHead)
#         if m.dim() < 3:
#             m = m.reshape((-1, 3, 3))
#         # Simplified version for brevity - use original if needed
#         u, s, v = torch.linalg.svd(m)
#         # Correction for det=-1 case
#         det = torch.det(torch.matmul(u, v.transpose(-2, -1)))
#         v_fix = v.clone()
#         v_fix[det < 0, :, -1] = -v_fix[det < 0, :, -1] # Flip the sign of the last column of V
#         r = torch.matmul(u, v_fix.transpose(-2, -1))
#         # Original version from PoseHead might be slightly different, ensure correctness
#         # m_transpose = torch.transpose(torch.nn.functional.normalize(m, p=2, dim=-1), dim0=-1, dim1=-2)
#         # u, s, v = torch.svd(m_transpose)
#         # det = torch.det(torch.matmul(v, u.transpose(-2, -1)))
#         # r = torch.matmul(
#         #     torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
#         #     u.transpose(-2, -1)
#         # )
#         return r

#     def rotation_6d_to_matrix(self, d6):
#         # (Same as original PoseHead)
#         a1, a2 = d6[..., :3], d6[..., 3:]
#         b1 = F.normalize(a1, dim=-1)
#         b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
#         b2 = F.normalize(b2, dim=-1)
#         b3 = torch.cross(b1, b2, dim=-1)
#         return torch.stack((b1, b2, b3), dim=-2)

#     def convert_pose_to_4x4(self, B, out_r, out_t, device):
#         # (Same as original PoseHead)
#         if self.rot_representation=='9D':
#             out_r = self.svd_orthogonalize(out_r)  # [N,3,3]
#         else:
#             out_r = self.rotation_6d_to_matrix(out_r)
#         pose = torch.zeros((B, 4, 4), device=device)
#         pose[:, :3, :3] = out_r
#         pose[:, :3, 3] = out_t
#         pose[:, 3, 3] = 1.
#         return pose

#     def forward(self, decout, img_shape):
#         # `decout` is expected to be a list/tuple of decoder layer outputs
#         # decout[0] = encoder features projected to decoder dim
#         # decout[-1] = final decoder layer output
#         enc_feat_proj = decout[0]
#         dec_feat_final = decout[-1]
#         B, S, D_dec = dec_feat_final.shape
#         H, W = img_shape

#         # --- Pose Path ---
#         # Uses final decoder features
#         pose_feat = self.proj_pose(dec_feat_final) # B, S, D_pose_feat
#         pose_feat = pose_feat.transpose(-1, -2).view(B, -1, H // self.patch_size, W // self.patch_size)
#         for i in range(self.num_resconv_block):
#             pose_feat = self.res_conv[i](pose_feat)
#         pose_feat = self.avgpool(pose_feat)         # B, D_pose_feat, 1, 1
#         pose_feat = pose_feat.view(B, -1)           # B, D_pose_feat
#         pose_feat = self.more_mlps(pose_feat)       # B, D_pose_feat
#         out_t = self.fc_t(pose_feat)                # B, 3
#         out_r = self.fc_rot(pose_feat)              # B, 9 or 6
#         pose_4x4 = self.convert_pose_to_4x4(B, out_r, out_t, dec_feat_final.device)

#         # --- Descriptor Path ---
#         # Uses concatenated projected encoder + final decoder features
#         cat_output = torch.cat([enc_feat_proj, dec_feat_final], dim=-1) # B, S, D_enc + D_dec
#         desc_feat = self.desc_mlp(cat_output) # B, S, (desc_dim + desc_conf_dim) * patch^2
#         desc_feat = desc_feat.transpose(-1, -2).view(B, -1, H // self.patch_size, W // self.patch_size)
#         desc_feat = F.pixel_shuffle(desc_feat, self.patch_size) # B, (desc_dim + desc_conf_dim), H, W

#         # --- Combine Results & Post-process ---
#         res = {"pose": pose_4x4}

#         # Extract descriptors and potentially confidence
#         descs = desc_feat[:, :self.desc_dim, :, :]
#         # Apply L2 normalization to descriptors
#         res["desc"] = F.normalize(descs, p=2, dim=1)

#         if self.predict_desc_conf:
#             # Apply activation (e.g., softplus or exp) to confidence
#             # Using softplus as an example
#             desc_conf = F.softplus(desc_feat[:, self.desc_dim:, :, :])
#             res["desc_conf"] = desc_conf
#         # else: # Optional: If no separate conf, maybe add a default conf=1 or clone pose conf if available
#         #    res["desc_conf"] = torch.ones_like(res["desc"][:, :1, :, :])


#         return res

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from pdb import set_trace as bb


# code adapted from 'https://github.com/nianticlabs/marepo/blob/9a45e2bb07e5bb8cb997620088d352b439b13e0e/transformer/transformer.py#L172'
class ResConvBlock(nn.Module):
    """
    1x1 convolution residual block
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.head_skip = nn.Identity() if self.in_channels == self.out_channels else nn.Conv2d(self.in_channels, self.out_channels, 1, 1, 0)
        self.res_conv1 = nn.Conv2d(self.in_channels, self.out_channels, 1, 1, 0)
        self.res_conv2 = nn.Conv2d(self.out_channels, self.out_channels, 1, 1, 0)
        self.res_conv3 = nn.Conv2d(self.out_channels, self.out_channels, 1, 1, 0)

    def forward(self, res):
        x = F.relu(self.res_conv1(res))
        x = F.relu(self.res_conv2(x))
        x = F.relu(self.res_conv3(x))
        res = self.head_skip(res) + x
        return res


# parts of the code adapted from 'https://github.com/nianticlabs/marepo/blob/9a45e2bb07e5bb8cb997620088d352b439b13e0e/transformer/transformer.py#L193'
class PoseHead(nn.Module):
    """ 
    pose regression head
    """
    def __init__(self, 
                 net, 
                 num_resconv_block=2,
                 rot_representation='9D'):
        super().__init__()
        self.patch_size = net.patch_embed.patch_size[0]
        self.num_resconv_block = num_resconv_block
        self.rot_representation = rot_representation  

        output_dim = 4*self.patch_size**2

        self.proj = nn.Linear(net.dec_embed_dim, output_dim)
        self.res_conv = nn.ModuleList([copy.deepcopy(ResConvBlock(output_dim, output_dim)) 
            for _ in range(self.num_resconv_block)])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.more_mlps = nn.Sequential(
            nn.Linear(output_dim,output_dim),
            nn.ReLU(),
            nn.Linear(output_dim,output_dim),
            nn.ReLU()
            )
        self.fc_t = nn.Linear(output_dim, 3)
        if self.rot_representation=='9D':
            self.fc_rot = nn.Linear(output_dim, 9)
        else:
            self.fc_rot = nn.Linear(output_dim, 6)
        
        # ===== FAR-inspired Scale-aware Head =====
        self.fc_scale = nn.Linear(output_dim, 1)
        self.max_scale = 10.0  # Maximum scale factor
        
    def svd_orthogonalize(self, m):
        """Convert 9D representation to SO(3) using SVD orthogonalization.

        Args:
          m: [BATCH, 3, 3] 3x3 matrices.

        Returns:
          [BATCH, 3, 3] SO(3) rotation matrices.
        """
        if m.dim() < 3:
            m = m.reshape((-1, 3, 3))
        m_transpose = torch.transpose(torch.nn.functional.normalize(m, p=2, dim=-1), dim0=-1, dim1=-2)
        u, s, v = torch.svd(m_transpose)
        det = torch.det(torch.matmul(v, u.transpose(-2, -1)))
        # Check orientation reflection.
        r = torch.matmul(
            torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
            u.transpose(-2, -1)
        )
        return r

    def rotation_6d_to_matrix(self, d6):  # code from pytorch3d
        """
        Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
        using Gram--Schmidt orthogonalization per Section B of [1].
        Args:
            d6: 6D rotation representation, of size (*, 6)

        Returns:
            batch of rotation matrices of size (*, 3, 3)

        [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
        On the Continuity of Rotation Representations in Neural Networks.
        IEEE Conference on Computer Vision and Pattern Recognition, 2019.
        Retrieved from http://arxiv.org/abs/1812.07035
        """
        a1, a2 = d6[..., :3], d6[..., 3:]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-2)
    
    def convert_pose_to_4x4(self, B, out_r, out_t, device):
        if self.rot_representation=='9D':
            out_r = self.svd_orthogonalize(out_r)  # [N,3,3]
        else:
            out_r = self.rotation_6d_to_matrix(out_r)
        pose = torch.zeros((B, 4, 4), device=device)
        pose[:, :3, :3] = out_r
        pose[:, :3, 3] = out_t
        pose[:, 3, 3] = 1.
        return pose

    def forward(self, decout, img_shape):
        H, W = img_shape
        tokens = decout[-1]
        B, S, D = tokens.shape
        
        feat = self.proj(tokens)  # B,S,D
        feat = feat.transpose(-1, -2).view(B, -1, H//self.patch_size, W//self.patch_size)
        for i in range(self.num_resconv_block):
            feat = self.res_conv[i](feat)

        feat = self.avgpool(feat)
        feat = feat.view(feat.size(0), -1)

        feat = self.more_mlps(feat)  # [B, D_]
        out_t = self.fc_t(feat)  # [B,3]
        out_r = self.fc_rot(feat)  # [B,9]
        
        # ===== FAR-inspired Scale prediction =====
        out_scale = self.fc_scale(feat)  # [B,1]
        scale_factor = torch.sigmoid(out_scale) * self.max_scale  # [B,1]
        
        # Apply scale to translation (direction * scale)
        out_t_normalized = F.normalize(out_t, p=2, dim=-1)  # [B,3]
        out_t_scaled = out_t_normalized * scale_factor  # [B,3]
        
        pose = self.convert_pose_to_4x4(B, out_r, out_t_scaled, tokens.device)
        res = {"pose": pose, "scale": scale_factor}

        return res
