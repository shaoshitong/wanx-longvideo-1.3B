import torch, os, sys





def sst_load_state_dict(pretrained_model_path):
    def modify_state_dict(state_dict):  # TODO (DMD2): debug
        new_state_dict = {}
        crucial_key = ["vae", "module"]     
        crucial_dict = [dict(), dict()]
        if any("wanx_unimodel.guidance_model.feedforward_model." in key for key in state_dict.keys()):
            tag = 1
        else:
            tag = 0
        for key, value in state_dict.items():
            if tag == 1:
                if "wanx_unimodel.guidance_model.feedforward_model." in key:
                    new_key = key.replace("wanx_unimodel.guidance_model.feedforward_model.", "")
                    crucial_dict[1][new_key] = value
                elif "vae." in key:
                    new_key = key.replace("vae.", "")
                    crucial_dict[0][new_key] = value  
                else:
                    new_state_dict[key] = value
            else:
                if "model." in key:
                    new_key = key[6:]
                    if not new_key in crucial_dict[1]:
                        crucial_dict[1][new_key] = value
                elif "model_ema." in key:
                    new_key = key[10:]
                    crucial_dict[1][new_key] = value
                elif "vae." in key:
                    new_key = key.replace("vae.", "")
                    crucial_dict[0][new_key] = value  
                else:
                    new_state_dict[key] = value
        new_state_dict[crucial_key[0]] = crucial_dict[0]
        new_state_dict[crucial_key[1]] = crucial_dict[1]
        return new_state_dict

    load_keys = ["state_dict", "module"]
    try:
        model_path = os.path.join(pretrained_model_path, "mp_rank_00_model_states.pt")
        state_dict = torch.load(model_path, map_location="cpu")
    except:
        try:
            model_path = os.path.join(pretrained_model_path, "pytorch_model.bin") if not pretrained_model_path.endswith(".pth") else pretrained_model_path
            state_dict = torch.load(model_path, map_location="cpu")
        except:
            model_path = pretrained_model_path
            state_dict = torch.load(model_path, map_location="cpu")
            
    for load_key in load_keys:
        if load_key in state_dict:
            state_dict = state_dict[load_key]
            break
        else:
            print(f"### HunYuan 3D Transformer: missing key: {load_key} in the checkpoint: {model_path}.")
    _state_dict  = modify_state_dict(state_dict)["module"] # TODO DEBUG
    if not len(_state_dict.keys()) == 0:
        state_dict = _state_dict
    return state_dict


path = "/data/shitong/pretrained_weights/dmd_model_720p_0806_final.pth"

ckpt = sst_load_state_dict(path)
torch.save(ckpt, path.replace(".pth", "_lightweight.bin"))
