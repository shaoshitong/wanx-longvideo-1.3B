import torch

model_path1 = '/mnt/weka/sr_workspace/video-dit/outputs/ckpt/stage2_hunyuan_audio_540x960x65_norminit_Audiolr1e-4_lr1e-5_weidecy0_52Kdata_txtEmbed_TrainAll_PAST/epoch=0-step=2000.pth'
dict1 = torch.load(model_path1, mmap=True, map_location='cpu')['state_dict']

model_path2 = '/data/hongwei/pretrained_weights/hy-video-i2v-0101/global_step16000/mp_rank_00_model_states.pt'
dict2 = torch.load(model_path2, mmap=True, map_location='cpu')['module']

# import pdb; pdb.set_trace()
# for key in dict1.keys():
#     if 'guidance' in key:
#         print(key)

dict_new = {}
for key in dict2.keys():
    # if key.startswith('model.'):
    #     # dict_new[key[6:]] = dict2[key]
    #     continue
    # elif key.startswith('vae.'):
    #     continue
    # elif key.startswith('model_ema.'):
    #     dict_new[f'model_ema.{key}'] = dict2[key]
    #     # continue
    # else:
    #     print(key)
    #     dict_new[key] = dict2[key]
    dict_new[f'model.{key}'] = dict2[key]
    # dict_new[f'model.{key}'] = dict2[key]

dict_new1 = {}
for key in dict1.keys():
    if key.startswith('model_ema.'):
        # dict_new[key[6:]] = dict2[key]
        continue
    elif key.startswith('vae.'):
        continue
    elif 'audio' in key:
        continue
    else:
        # print(key)
        dict_new1[key] = dict1[key]

keys_in_dict1_not_in_dict2 = dict_new1.keys() - dict_new.keys()
keys_in_dict2_not_in_dict1 = dict_new.keys() - dict_new1.keys()

# 打印不同的键
print("In dict1 but not in dict2:", sorted(keys_in_dict1_not_in_dict2))
print("In dict2 but not in dict1:", sorted(keys_in_dict2_not_in_dict1))