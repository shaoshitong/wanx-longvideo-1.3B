import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import subprocess
# import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import torch

# # Step 1: Extract audio from the video file and convert it to 16kHz mono WAV
# def extract_audio(input_video, output_audio):
#     command = [
#         "ffmpeg",
#         "-i", input_video,
#         "-ar", "16000",  # Set sample rate to 16kHz
#         "-ac", "1",       # Set number of channels to mono
#         "-y",              # Overwrite output file if it exists
#         output_audio
#     ]
#     subprocess.run(command, check=True)

# Input and output file paths
input_video = "test.mp4"
output_audio = "test.wav"

# Extract and preprocess the audio
#extract_audio(input_video, output_audio)

# BUG model
# 
# Step 2: Load the pre-trained Wav2Vec2 model and processor
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

# Step 3: Load the audio file
# waveform, sample_rate = torchaudio.load(output_audio)

# # Calculate audio length in seconds
# audio_length = waveform.size(1) / sample_rate
# print(f"Audio Length: {audio_length:.2f} seconds")

# Resample if the audio is not already at 16kHz
# if sample_rate != 16000:
#     transform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
#     waveform = transform(waveform)

# Step 4: Process the audio to extract encoder embeddings
# input_values = processor(waveform.squeeze().numpy(), return_tensors="pt", sampling_rate=16000, padding="longest").input_values

# Get the encoder's hidden states (embeddings)
# print("Input Values Shape:", input_values.shape)
# with torch.no_grad():
#     encoder_outputs = model.wav2vec2(input_values).last_hidden_state  # Shape: (batch_size, sequence_length, hidden_size)

# print("Encoder Outputs Shape:", encoder_outputs.shape)
# Optionally, feed the embeddings into the final classification layer




npz_path_root = "/mnt/weka/hw_workspace/video-dit-main-0107/tmp_train_states"

import os
import numpy as np
import einops
for file_name in os.listdir(npz_path_root):
    if "mp4" in file_name:
        continue
    npz_path = os.path.join(npz_path_root, file_name)
    npz = np.load(npz_path,allow_pickle=True)
    audio_feature = npz["audio_feature"]
    audio_feature = torch.from_numpy(audio_feature) #.squeeze(0) audio_feature=> 1,3072,17,130

    audio_feature_arr = einops.rearrange(audio_feature, 'bz c f (w b) -> bz f w b c',b=13, w=10) # 65 81
    audio_feature_arr = audio_feature_arr[:,:,:,-1,:]#.squeeze(2)
    audio_feature_arr = einops.rearrange(audio_feature_arr, 'bz f w c -> bz (f w) c')
    audio_feature_arr = einops.rearrange(audio_feature_arr,  'bz s (g c) -> (bz g) s c', g=4)
    #audio_feature 10x13 
    # 13取last
    # 10取4和5
    import pdb; pdb.set_trace()
    audio_feature_arr_tmp = einops.rearrange(audio_feature_arr,  '(bz g) s c -> bz s g c', g=4)
    audio_feature_arr_tmp2 = audio_feature_arr_tmp.reshape(17, 10, 4, -1)[:, 1:-1, 0, :].reshape(1, -1, 768)
    logits = model.lm_head(audio_feature_arr_tmp2)  # Shape: (batch_size, sequence_length, vocab_size)
    # Decode the transcription
    predicted_ids = torch.argmax(logits, dim=-1)
    # BUG decode is here
    # import pdb;pdb.set_trace()
    transcription = processor.batch_decode(predicted_ids)
    print(file_name,"Transcription:", transcription[0])
