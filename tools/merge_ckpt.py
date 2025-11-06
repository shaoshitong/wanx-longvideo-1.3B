import torch

base_path = "/mnt/weka/training_runs/ckpt/i2v-step=16000/mp_rank_00_model_states_transfer_ema.pth"

audio_path = "/mnt/weka/st_workspace/video-dit-ait2v_0115/outputs/ckpt_0116/stage_540x960x65_mh_audioOnlyLR3e-5_5ksample_skip1_simpleca_v1.2_0113_8nodes_FaceMaskLoss_exp1_saining/epoch=0-step=1200.pth"

import pdb;pdb.set_trace()
base_model = torch.load(base_path, map_location="cpu")
audio_model = torch.load(audio_path, map_location="cpu")

audio_model['state_dict'].update(base_model['state_dict'])

torch.save(audio_model, "/mnt/weka/hw_workspace/video-dit-main-0107/outputs/ckpt/fused_ckpt/epoch=0-step=1200_merged.pth")
