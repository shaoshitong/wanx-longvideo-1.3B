import torch
import argparse
from copy import deepcopy
from omegaconf import OmegaConf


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
    model_path = pretrained_model_path
    state_dict = torch.load(model_path, map_location="cpu")

    for load_key in load_keys:
        if load_key in state_dict:
            state_dict = state_dict[load_key]
            break
        else:
            print(f"### HunYuan 3D Transformer: missing key: {load_key} in the checkpoint: {model_path}.")
    _state_dict = modify_state_dict(state_dict)["module"]  # TODO DEBUG
    if not len(_state_dict.keys()) == 0:
        state_dict = _state_dict
    return state_dict



def load_checkpoint(ckpt_path):
    """
    # Load checkpoint and handle different checkpoint formats
    """
    print(f"Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if "state_dict" in ckpt:
        return ckpt["state_dict"]
    elif "model" in ckpt:
        return ckpt["model"]
    elif "module" in ckpt:
        # Convert module format to model format
        dict2 = ckpt["module"]
        dict_new = {f'model.{key}': value for key, value in dict2.items()}
        return dict_new
    else:
        return ckpt

def interpolate_weights(weight1, weight2, alpha1, alpha2):
    """
    # Perform linear interpolation between two weights
    # alpha: weight of the first model (0.0 to 1.0)
    """
    return alpha1 * weight1 + alpha2 * weight2    

def main():
    parser = argparse.ArgumentParser(description='Model weights interpolation')
    parser.add_argument('--model1', type=str, required=True, help='Path to first model checkpoint')
    parser.add_argument('--model2', type=str, required=True, help='Path to second model checkpoint')
    parser.add_argument('--alpha1', type=float, default=0.5, help='Interpolation ratio (0.0 to 1.0)')
    parser.add_argument('--alpha2', type=float, default=0.5, help='Interpolation ratio (0.0 to 1.0)')
    parser.add_argument('--output', type=str, required=True, help='Output path for interpolated weights')
    args = parser.parse_args()

    # Validate alpha value
    # Load both models
    state_dict1 = sst_load_state_dict(args.model1)
    state_dict2 = sst_load_state_dict(args.model2)

    # Create new state dict for interpolated weights
    interpolated_state = {}

    # Verify keys match
    if state_dict1.keys() != state_dict2.keys():
        print("Warning: Model structures differ!")
        print("Keys only in model1:", set(state_dict1.keys()) - set(state_dict2.keys()))
        print("Keys only in model2:", set(state_dict2.keys()) - set(state_dict1.keys()))
    
    # Perform interpolation
    for key in state_dict1.keys():
        if key in state_dict2:
            weight1 = state_dict1[key]
            weight2 = state_dict2[key]
            
            if weight1.shape != weight2.shape:
                print(f"Warning: Shape mismatch for {key}, skipping")
                continue
                
            interpolated_state[key] = interpolate_weights(weight1, weight2, args.alpha1, args.alpha2)

    # Save interpolated weights
    print(f"Saving interpolated weights to: {args.output}")
    torch.save({
        "state_dict": interpolated_state
    }, args.output)

if __name__ == "__main__":
    main()
    
    
"""
python interpolate_ckpt.py \
    --model1 /data/user/sshao213/VDM_Training/VDM_Training/wanx-dmd/outputs/dmd_0831_lr_5en7_cfg2p5_human_data/a_fuguang_dmd_human_data/epoch=0-step=700.ckpt/pytorch_model.bin \
    --model2 /data/user/sshao213/VDM_Training/VDM_Training/wanx-dmd/outputs/dmd_0831_lr_5en7_cfg2p5_human_data/a_fuguang_dmd_human_data/epoch=0-step=800.ckpt/pytorch_model.bin \
    --alpha1 -0.2 --alpha2 1.4 \
    --output ./fuguang_merge_1.pth

python interpolate_ckpt.py \
    --model1 /data/user/sshao213/VDM_Training/VDM_Training/wanx-dmd/outputs/dmd_0831_lr_5en7_cfg2p5_human_data/a_fuguang_dmd_human_data/epoch=0-step=900.ckpt/pytorch_model.bin \
    --model2 ./fuguang_merge_1.pth \
    --alpha1 -0.2 --alpha2 1.0 \
    --output ./fuguang_merge_dmd_0902.pth
"""
