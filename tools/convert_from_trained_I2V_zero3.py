
"""
DeepSpeed Zero-3 Checkpoint Converter for Image-to-Video Models

This script converts DeepSpeed Zero-3 sharded checkpoints to a consolidated fp32 state dict.
Specifically designed for image-to-video model checkpoints, it merges distributed training
artifacts into a single PyTorch state dictionary file.

Usage:
    python convert_from_trained_zero3.py --ckpt /path/to/checkpoint/directory

The script will:
1. Load the distributed Zero-3 checkpoint from the specified directory
2. Convert and consolidate it into a single fp32 state dictionary
3. Save the result as 'mp_rank_00_model_states.pt' in the same directory
"""
import os
import argparse
from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict

def convert_checkpoint(ckpt_dir):
    """Convert DeepSpeed Zero-3 checkpoint to fp32 state dict"""
    output_path = os.path.join(ckpt_dir, "mp_rank_00_model_states.pt")
    convert_zero_checkpoint_to_fp32_state_dict(ckpt_dir, output_path)
    print(f"Convert {ckpt_dir} to {output_path} done")


def convert_checkpoint_audio(ckpt_dir):
    """AUDIO: Convert DeepSpeed Zero-3 checkpoint to fp32 state dict"""
    print('convert audio checkpoint')
    output_path = ckpt_dir.replace('.ckpt', '.pth')
    convert_zero_checkpoint_to_fp32_state_dict(ckpt_dir, output_path)
    print(f"Convert {ckpt_dir} to {output_path} done")

def main():
    parser = argparse.ArgumentParser(description='Convert DeepSpeed Zero-3 checkpoint to fp32')
    parser.add_argument('--ckpt', type=str, required=True,
                      help='Path to the checkpoint directory')
    parser.add_argument('--audio', action='store_true', help='Convert audio checkpoint')
    args = parser.parse_args()

    if args.audio:
        convert_checkpoint_audio(args.ckpt)
    else:
        convert_checkpoint(args.ckpt)

if __name__ == "__main__":

    main()