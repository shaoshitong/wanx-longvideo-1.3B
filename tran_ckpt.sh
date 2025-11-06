cd /data/user/sshao213/VDM_Training/VDM_Training/wanx-dmd/outputs/dmd_0918_lr_5en7_cfg2p5_vsa_human_data/a_fuguang_dmd_vsa_human_data/

cd epoch=0-step=700.ckpt && rm -rf pytorch_model.bin && CUDA_VISIBLE_DEVICES=0 python zero_to_fp32.py . pytorch_model.bin &
cd epoch=0-step=800.ckpt && rm -rf pytorch_model.bin && CUDA_VISIBLE_DEVICES=1 python zero_to_fp32.py . pytorch_model.bin &
cd epoch=0-step=900.ckpt && rm -rf pytorch_model.bin && CUDA_VISIBLE_DEVICES=2 python zero_to_fp32.py . pytorch_model.bin &
cd epoch=0-step=1000.ckpt && rm -rf pytorch_model.bin && CUDA_VISIBLE_DEVICES=1 python zero_to_fp32.py . pytorch_model.bin &