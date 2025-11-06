# from tools.zero_to_fp32 import fix_ema_state_dict
import torch
import sys
import copy
from tqdm import tqdm

def add_ema_weigts_to_ckpt():
    # ckpt_path = "/mnt/weka/jt_workspace/code/video-dit/tmp_data/epoch=0-step=1250.pth"
    # ckpt_path = "/mnt/weka/training_runs/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3/with_EMA_epoch=0-step=15100.pth"
    ckpt_path = "/mnt/weka/hw_workspace/thirdparty/model_weights/apdcephfs_nj8/share_301739632/2_public_experiments/log_EXP_ptm_i2v/hymm_video_ariesT2_stage4_i2v_1207_origin_tp_fix_image_semantic_injection/2024.12.25-11.52.20/checkpoint/global_step16000/pytorch_result/mp_rank_00_model_states.pt"
    ckpt = torch.load(ckpt_path, mmap=True, map_location="cpu")
    res = copy.deepcopy(ckpt)
    res["state_dict"] = {}
    res["module"] = {}
    
    if 'state_dict' in ckpt:
        print(f"state_dict in ckpt: {len(ckpt['state_dict'])}")
        for k, v in tqdm(ckpt['state_dict'].items()):
            if "model." in k:
                k_remain = k.replace("model.", "").replace(".", "")
                res['state_dict']['model_ema.' + k_remain] = v
                res['state_dict'][k] = v
            elif "model_ema." in k:
                pass
            else:
                res['state_dict'][k] = v
    
    if 'module' in ckpt:
        print(f"module in ckpt: {len(ckpt['module'])}")
        for k in tqdm(ckpt['module'].keys()):
            res['state_dict']['model.'+k] = ckpt['module'][k]
            res["state_dict"]['model_ema.'+k.replace(".", "")] = ckpt['module'][k]

    # torch.save(res, "/mnt/weka/training_runs/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3/with_EMA_epoch=0-step=15100_transfer_ema.pth")
    torch.save(res, "/mnt/weka/hw_workspace/thirdparty/model_weights/apdcephfs_nj8/share_301739632/2_public_experiments/log_EXP_ptm_i2v/hymm_video_ariesT2_stage4_i2v_1207_origin_tp_fix_image_semantic_injection/2024.12.25-11.52.20/checkpoint/global_step16000/pytorch_result/mp_rank_00_model_states_transfer_ema.pth")

def split_model_ema_weights(load_model_state_dict):
    model_state_dict = {}
    model_ema_state_dict = {}
    for k, v in load_model_state_dict.items():
        if "model_ema" in k:
            model_ema_state_dict[k.replace("model_ema.", "model.")] = v
        else:
            model_state_dict[k] = v

    # import pdb; pdb.set_trace()

    # assert len(model_state_dict) == len(model_ema_state_dict)

    new_model_ema_state_dict = {}
    for key in model_state_dict.keys():
        # import pdb; pdb.set_trace()
        s_key = 'model.' + key.replace('model.', '').replace('.', '')
        if s_key in model_ema_state_dict:
            print(f"key {s_key} in model_ema_state_dict")
            new_model_ema_state_dict[key] = model_ema_state_dict[s_key]
        else:
            new_model_ema_state_dict[key] = model_state_dict[key]
            print(f"key {s_key} not in model_ema_state_dict")

    return model_state_dict, new_model_ema_state_dict

if __name__ == "__main__":
    # python tools/convert_model_with_new_ema.py
    # add_ema_weigts_to_ckpt()
    import pdb; pdb.set_trace()
    ckpt_path = "/mnt/weka/hw_workspace/video-dit-main-0107/outputs/ckpt/stage_540x960x65_mh_audioTrainAllLR3e-5_nogate_skip2/epoch=0-step=500.pth"
    ckpt = torch.load(ckpt_path, mmap=True, map_location="cpu")
    model_state_dict, model_ema_state_dict = split_model_ema_weights(ckpt["state_dict"])
    import pdb; pdb.set_trace()
