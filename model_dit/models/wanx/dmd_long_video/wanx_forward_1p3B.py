import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.amp as amp
from einops import rearrange

def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


def ckpt_wrapper(module):
    def ckpt_forward(*inputs):
        outputs = module(*inputs)
        return outputs

    return ckpt_forward
        
def classify_forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        txt_uncond=None,
        audio_feature=None,
        face_mask=None,
        face_clip_fea=None,
        classify_mode: bool = False,
        new_head=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        _, ot, oh, ow = x[0].shape
        bsz = len(x)
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32


        if txt_uncond is not None:
            txt_embed_len =  self.text_len 
            context[txt_uncond] = self.neg_prompt_embed.to(device=context.device, dtype=context.dtype)
            
        # context
        context_lens = None
        # import pdb; pdb.set_trace()
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            if self.use_siglip:
                context_clip = self.img_emb_siglip(clip_fea)  # bs x 257 x dim
            else:
                context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            if face_clip_fea is not None:
               context_face_clip = self.img_face_emb_siglip(face_clip_fea)
               context_clip = context_clip + context_face_clip

            
            context = torch.concat([context_clip, context], dim=1)

        #process audio feature
        if audio_feature is not None:

            ori_audio_feature = audio_feature
            audio_feature_arr = rearrange(audio_feature, 'bz c f (w b) -> bz f w b c',b=13, w=10) # 65 81
            audio_feature_arr = rearrange(audio_feature_arr, 'bz f w b (g c) -> bz f w b g c',g = 4)
            audio_feature_arr = audio_feature_arr[:, :, :, :, 3, :]

        if self.gradient_checkpointing and self.training:
            audio_proj_args = [audio_feature_arr]
            audio_feature_all = torch.utils.checkpoint.checkpoint(ckpt_wrapper(self.audio_proj), *audio_proj_args, use_reentrant=False)
        else:
            audio_feature_all = self.audio_proj(audio_feature_arr) # 1, 3072, 21, 130

        if face_mask is not None:
            with torch.no_grad():
                face_mask_attn = torch.nn.functional.interpolate(rearrange(face_mask, "b c f h w -> (b f) c h w"), (oh // 2, ow // 2), mode="nearest")
                face_mask_attn = rearrange(face_mask_attn, "(b f) c h w -> b (f h w) c", f=ot)
        else:
            face_mask_attn = 1.

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens)
        
        if classify_mode:
            for idx, block in enumerate(self.blocks[:8]):
                if self.audio_enable and (idx in self.audio_insert_list):
                    audio_block = self.audio_insert_model[idx]
                    kwargs['audio_block'] = audio_block
                    kwargs['audio_feature_all'] = audio_feature_all
                    kwargs['bsz'] = bsz
                    kwargs['ot'] = ot
                    kwargs['face_mask_attn'] = face_mask_attn
                x = torch.utils.checkpoint.checkpoint(block, x, **kwargs, use_reentrant=False)

            # head
            x = new_head(x, e)

            # unpatchify
            x = self.unpatchify(x, grid_sizes)
            return [u.float() for u in x]
        else:
            for layer_num, block in enumerate(self.blocks):
                # x = block(x, **kwargs)
                if self.audio_enable and (layer_num in self.audio_insert_list):
                    audio_block = self.audio_insert_model[layer_num]
                    kwargs['audio_block'] = audio_block
                    kwargs['audio_feature_all'] = audio_feature_all
                    kwargs['bsz'] = bsz
                    kwargs['ot'] = ot
                    kwargs['face_mask_attn'] = face_mask_attn
                if self.gradient_checkpointing:
                    # rank_zero_info(f"Using gradient checkpointing, idx block {idx}")
                    x = torch.utils.checkpoint.checkpoint(block, x, **kwargs, use_reentrant=False)
                else:
                    x = block(x, **kwargs)

            # head
            x = self.head(x, e)

            # unpatchify
            x = self.unpatchify(x, grid_sizes)
            return [u.float() for u in x]
