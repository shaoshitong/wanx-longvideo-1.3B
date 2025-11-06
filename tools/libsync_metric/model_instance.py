#!/usr/bin/python
# -*- coding: utf-8 -*-
# Video 25 FPS, Audio 16000HZ

import torch
import numpy
import time, math
import cv2
import python_speech_features
from scipy import signal
from model import *
import ffmpeg
import numpy as np


# ==================== Get OFFSET ====================


def calc_pdist_vectorized(feat1, feat2, vshift=10):
    win_size = vshift * 2 + 1

    feat2p = torch.nn.functional.pad(feat2, (0, 0, vshift, vshift))

    feat1_windows = feat1.unsqueeze(-1).repeat(1, 1, win_size).permute(0, 2, 1)
    feat2p_windows = feat2p.unfold(0, win_size, 1).permute(0, 2, 1)

    output = torch.nn.functional.pairwise_distance(feat1_windows, feat2p_windows)

    return output


# ==================== MAIN DEF ====================
run_bs = 20
vshift = 25


class SyncNetInstance(torch.nn.Module):

    def __init__(self, model_path, dropout=0, num_layers_in_fc_layers=1024):
        super(SyncNetInstance, self).__init__()

        self.__S__ = S(num_layers_in_fc_layers=num_layers_in_fc_layers).cuda()

        self.loadParameters(model_path)

    def evaluate(self, face_imgs, sample_rate, audio):

        self.__S__.eval()

        """
        face_imgs: (224, 224, 3, 80)
        """
        len_img = face_imgs.shape[3]

        im = face_imgs
        im = numpy.expand_dims(im, axis=0)
        im = numpy.transpose(im, (0, 3, 4, 1, 2)) # N x 3 x 80 x 224 x 224

        imtv = torch.autograd.Variable(torch.from_numpy(im.astype(float)).float())

        # ========== ==========
        # Load audio
        # ========== ==========

        mfcc = zip(*python_speech_features.mfcc(audio, sample_rate))
        mfcc = numpy.stack([numpy.array(i) for i in mfcc])

        cc = numpy.expand_dims(numpy.expand_dims(mfcc, axis=0), axis=0)
        cct = torch.autograd.Variable(torch.from_numpy(cc.astype(float)).float())

        print('======================')
        print("cct.shape: ", cct.shape)
        print("imtv.shape: ", imtv.shape)
        print('======================')
        # ========== ==========
        # Check audio and video input length
        # ========== ==========

        target_audio_length = int(len_img * (16000 / 25))  # Calculate target audio length
        if len(audio) != target_audio_length:
            if len(audio) < target_audio_length:
                # If audio is shorter, resample to extend it
                print("WARNING: Audio (%.4fs) is shorter than video (%.4fs). Resampling audio..." % (float(len(audio)) / 16000, float(len_img) / 25))
                audio = signal.resample(audio, target_audio_length)
            else:
                # If audio is longer, simply truncate it
                print("WARNING: Audio (%.4fs) is longer than video (%.4fs). Truncating audio..." % (float(len(audio)) / 16000, float(len_img) / 25))
                audio = audio[:target_audio_length]
            print("After processing - Audio: %.4fs, Video: %.4fs" % (float(len(audio)) / 16000, float(len_img) / 25))
        min_length = min(len_img, math.floor(len(audio) / 640))

        # ========== ==========
        # Generate video and audio feats
        # ========== ==========

        lastframe = min_length - 5
        im_feat = []
        cc_feat = []

        tS = time.time()
        for i in range(0, lastframe, run_bs):

            im_batch = [imtv[:, :, vframe : vframe + 5, :, :] for vframe in range(i, min(lastframe, i + run_bs))]
            im_in = torch.cat(im_batch, 0)
            im_out = self.__S__.forward_lip(im_in.cuda())
            im_feat.append(im_out.data.cpu())

            cc_batch = [cct[:, :, :, vframe * 4 : vframe * 4 + 20] for vframe in range(i, min(lastframe, i + run_bs))]
            cc_in = torch.cat(cc_batch, 0)
            cc_out = self.__S__.forward_aud(cc_in.cuda())
            cc_feat.append(cc_out.data.cpu())

        im_feat = torch.cat(im_feat, 0)
        cc_feat = torch.cat(cc_feat, 0)


        dists = calc_pdist_vectorized(im_feat, cc_feat, vshift=vshift)
        mdist = torch.mean(dists, 0)

        minval, minidx = torch.min(mdist, 0)

        offset = vshift - minidx
        conf = torch.median(mdist) - minval
        
        dists_npy = numpy.array([dist.numpy() for dist in dists])
        return offset.numpy(), conf.numpy(), dists_npy

    def get_crop_face(self, image, dets, fidx):
        cs = 0.40
        bs = dets["s"][fidx]  # Detection box size
        bsi = int(bs * (1 + 2 * cs))  # Pad videos by this amount

        frame = numpy.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
        my = dets["y"][fidx] + bsi  # BBox center Y
        mx = dets["x"][fidx] + bsi  # BBox center X

        face = frame[int(my - bs) : int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)) : int(mx + bs * (1 + cs))]
        face = cv2.resize(face, (224, 224))
        return face

    def extract_feature(self, videofile):

        self.__S__.eval()

        # ========== ==========
        # Load video
        # ========== ==========
        cap = cv2.VideoCapture(videofile)

        frame_num = 1
        images = []
        while frame_num:
            frame_num += 1
            ret, image = cap.read()
            if ret == 0:
                break

            images.append(image)

        im = numpy.stack(images, axis=3)
        im = numpy.expand_dims(im, axis=0)
        im = numpy.transpose(im, (0, 3, 4, 1, 2))

        imtv = torch.autograd.Variable(torch.from_numpy(im.astype(float)).float())

        # ========== ==========
        # Generate video feats
        # ========== ==========

        lastframe = len(images) - 4
        im_feat = []

        tS = time.time()
        for i in range(0, lastframe, run_bs):

            im_batch = [imtv[:, :, vframe : vframe + 5, :, :] for vframe in range(i, min(lastframe, i + run_bs))]
            im_in = torch.cat(im_batch, 0)
            im_out = self.__S__.forward_lipfeat(im_in.cuda())
            im_feat.append(im_out.data.cpu())

        im_feat = torch.cat(im_feat, 0)

        # ========== ==========
        # Compute offset
        # ========== ==========

        # print("Compute time %.3f sec." % (time.time() - tS))

        return im_feat

    def loadParameters(self, path):
        loaded_state = torch.load(path, map_location=lambda storage, loc: storage)

        self_state = self.__S__.state_dict()

        for name, param in loaded_state.items():

            self_state[name].copy_(param)


def load_av_from_path(video_path, audio_path=None, audio_sample_rate=16000):
    """
    Load audio and video data from paths
    Args:
        video_path: path to video file
        audio_path: optional path to audio file. If None, extract audio from video
    Returns:
        video_data: numpy array of shape (224, 224, 3, T)
        audio_data: numpy array of shape (T*640,)
        sample_rate: audio sample rate (should be 16000)
    """
    # Load video
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Resize to 224x224
        frame = cv2.resize(frame, (224, 224))
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    
    # Stack frames to get (224, 224, 3, T)
    video_data = np.stack(frames, axis=-1)
    
    # Load audio
    if audio_path is None:
        # Extract audio from video
        stream = ffmpeg.input(video_path)
        audio, _ = (
            stream.audio
            .output('pipe:', format='f32le', acodec='pcm_f32le', ac=1, ar=audio_sample_rate)
            .run(capture_stdout=True, capture_stderr=True)
        )
        audio_data = np.frombuffer(audio, np.float32)
    else:
        # Load audio from separate file
        stream = ffmpeg.input(audio_path)
        audio, _ = (
            stream.output('pipe:', format='f32le', acodec='pcm_f32le', ac=1, ar=audio_sample_rate)
            .run(capture_stdout=True, capture_stderr=True)
        )
        audio_data = np.frombuffer(audio, np.float32)
    
    return video_data, audio_data, audio_sample_rate

if __name__ == "__main__":
    path_to_model_weights = "/mnt/weka/data_zjt/pretrained_weights/face_datasets/syncnet_v2.model"
    # dummy_images = numpy.ones((224, 224, 3, 800))
    # dummy_audio = numpy.ones((800000, 3))
    wav_paths = ["./unit_test/Surprised_vocal.wav", 
                 "./unit_test/Surprised_vocal.wav",
                 "./unit_test/Surprised_vocal.wav",
                 "./unit_test/quiet.wav",
                 "./unit_test/quiet.wav",
                 "./unit_test/quiet.wav",
                 ]
    mp4_paths = ["./unit_test/test_8_id-5Surprised_vocal_repeat-0_emaTrue_gaudio_10.0_gtext_1.0.mp4", 
                 "./unit_test/test_8_id-5Surprised_vocal_repeat-0_emaTrue_gaudio_10.0_gtext_2.0.mp4",
                 "./unit_test/test_8_id-5Surprised_vocal_repeat-0_emaTrue_gaudio_10.0_gtext_3.0.mp4",
                 "./unit_test/test_8_id-5Surprised_vocal_repeat-0_emaTrue_gaudio_10.0_gtext_1.0.mp4", 
                 "./unit_test/test_8_id-5Surprised_vocal_repeat-0_emaTrue_gaudio_10.0_gtext_2.0.mp4",
                 "./unit_test/test_8_id-5Surprised_vocal_repeat-0_emaTrue_gaudio_10.0_gtext_3.0.mp4"]
    count = 0
    for wav_path, mp4_path in zip(wav_paths, mp4_paths):
        video_data, audio_data, sample_rate = load_av_from_path(mp4_path, wav_path, audio_sample_rate=20005)
        test_instance = SyncNetInstance(model_path=path_to_model_weights).to("cuda")
        offset, conf, _ = test_instance.evaluate(video_data, sample_rate, audio_data)
        print(f"Count: {count}, Offset: {offset}, Confidence: {conf}")
        count += 1
