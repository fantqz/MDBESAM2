from dataclasses import dataclass, field

import torch
from torch import nn
from sam2.modeling.backbones.hieradet import Hiera
from sam2.modeling.backbones.image_encoder import FpnNeck, ImageEncoder
from sam2.modeling.memory_attention import MemoryAttention, MemoryAttentionLayer
from sam2.modeling.memory_encoder import CXBlock, Fuser, MaskDownSampler, MemoryEncoder
from sam2.modeling.position_encoding import PositionEmbeddingSine
from sam2.modeling.sam.transformer import RoPEAttention
from sam2.modeling.sam2_base import SAM2Base

from .ahag_snet import AHAGSNet
from .apgm import APGM


def build_sam2(size):
    trunk = Hiera(
        stages=(1, 2, 7, 2),
        global_att_blocks=(5, 7, 9),
        window_pos_embed_bkg_spatial_size=(7, 7),
    )
    neck = FpnNeck(
        PositionEmbeddingSine(256, warmup_cache=False),
        256,
        trunk.channel_list,
        fpn_top_down_levels=[2, 3],
        fpn_interp_model="nearest",
    )
    grid = (size // 16, size // 16)
    layer = MemoryAttentionLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=False,
        pos_enc_at_cross_attn_keys=True,
        pos_enc_at_cross_attn_queries=False,
        self_attention=RoPEAttention(256, 1, feat_sizes=grid, dropout=0.1),
        cross_attention=RoPEAttention(
            256, 1, feat_sizes=grid, kv_in_dim=64, rope_k_repeat=True, dropout=0.1
        ),
    )
    encoder = MemoryEncoder(
        64,
        MaskDownSampler(kernel_size=3, stride=2, padding=1),
        Fuser(CXBlock(256), 2),
        PositionEmbeddingSine(64, warmup_cache=False),
    )
    video = SAM2Base(
        ImageEncoder(trunk, neck, scalp=1),
        MemoryAttention(256, True, layer, 4),
        encoder,
        image_size=size,
        pred_obj_scores=True,
        pred_obj_scores_mlp=True,
        fixed_no_obj_ptr=True,
        binarize_mask_from_pts_for_mem_enc=True,
        sam_mask_decoder_extra_args=dict(dynamic_multimask_via_stability=True),
        directly_add_no_mem_embed=True,
        sigmoid_scale_for_mem_enc=20,
        sigmoid_bias_for_mem_enc=-10,
        use_high_res_features_in_sam=True,
        iou_prediction_use_sigmoid=True,
        use_obj_ptrs_in_encoder=True,
        add_tpos_enc_to_obj_ptrs=False,
        only_obj_ptrs_in_the_past_for_eval=True,
        use_mlp_for_obj_ptr_proj=True,
        multimask_output_in_sam=True,
        multimask_output_for_tracking=True,
        use_multimask_token_for_obj_ptr=True,
        multimask_min_pt_num=0,
    )
    video.pred_obj_scores = False
    return video


@dataclass
class VolumeState:
    images: torch.Tensor
    prompts: dict
    logits: torch.Tensor
    side_logits: torch.Tensor
    memory: dict = field(default_factory=dict)
    corrected: set = field(default_factory=set)

    @property
    def masks(self):
        return self.logits > 0


class MDBESAM2(nn.Module):
    def __init__(self, image_size=512):
        super().__init__()
        self.ahag_snet = AHAGSNet()
        self.apgm = APGM()
        self.sam2 = build_sam2(image_size)

    def _decode(self, state, z, prompt, bank, reverse=False):
        frame = state.images[z : z + 1].expand(-1, 3, -1, -1)
        backbone = self.sam2.forward_image(frame)
        _, features, positions, sizes = self.sam2._prepare_backbone_features(backbone)
        points, dense = prompt
        result = self.sam2.track_step(
            frame_idx=z,
            is_init_cond_frame=not bank["cond_frame_outputs"],
            current_vision_feats=features,
            current_vision_pos_embeds=positions,
            feat_sizes=sizes,
            point_inputs=points,
            mask_inputs=dense,
            output_dict=bank,
            num_frames=len(state.images),
            track_in_reverse=reverse,
            run_mem_encoder=True,
        )
        state.memory[z] = result
        state.logits[z] = result["pred_masks_high_res"][0]
        return result

    def segment(self, images):
        size = self.sam2.image_size
        if images.ndim != 4 or images.shape[1:] != (1, size, size):
            raise ValueError(
                "Expected a volume of shape (slices, 1, image_size, image_size)"
            )
        side_logits = self.ahag_snet(images)
        prompts = self.apgm(side_logits)
        state = VolumeState(
            images, prompts, torch.full_like(images, -20.0), side_logits
        )
        bank = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        for z, prompt in prompts.items():
            result = self._decode(state, z, prompt, bank)
            key = (
                "non_cond_frame_outputs"
                if bank["cond_frame_outputs"]
                else "cond_frame_outputs"
            )
            bank[key][z] = result
        return state

    def forward(self, images):
        return self.segment(images).logits

    @torch.no_grad()
    def refine(self, state, z, points=(), box=None, radius=None):
        if not 0 <= z < len(state.images):
            raise IndexError(z)
        prompt = self.apgm.interactive(state.logits[z : z + 1].sigmoid(), points, box)
        bank = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        anchor = self._decode(state, z, prompt, bank)
        state.corrected.add(z)
        for step in (-1, 1):
            bank = {"cond_frame_outputs": {z: anchor}, "non_cond_frame_outputs": {}}
            i = z + step
            while 0 <= i < len(state.images) and i not in state.corrected:
                if radius is not None and abs(i - z) > radius:
                    break
                result = self._decode(state, i, (None, None), bank, reverse=step < 0)
                bank["non_cond_frame_outputs"][i] = result
                i += step
        return state.logits.clone()
