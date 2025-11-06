import argparse
import os
import os.path as osp
import pickle
import shutil
import subprocess
import time
from tqdm import tqdm
from typing import Tuple
from pathlib import Path
from transformers import AutoModelForImageSegmentation
import cv2
import numpy as np

import torch
from decord import VideoReader
import torch.nn.functional as F
from torchvision.transforms.functional import normalize

def split_list_with_merge(input_list, batch_size):
    """Splits a list into batches with special merging rules."""
    batches = []
    current_batch = []
    
    for item in input_list:
        current_batch.append(item)
        if len(current_batch) == batch_size:
            batches.append(current_batch)
            current_batch = []

    # Check if the last batch needs to be handled
    if len(current_batch) >= 3:
        batches.append(current_batch)
    elif current_batch:
        if batches:
            # Merge with the last batch if it exists
            batches[-1].extend(current_batch)
        else:
            # Edge case: if the list is too small to form any batch
            batches.append(current_batch)
    
    return batches

class PointTracker:
    def __init__(self, device="cuda"):
        self.model = torch.hub.load("facebookresearch/co-tracker", "cotracker2v1")
        self.model.to(device)

class ForegroundSegmentor:
    def __init__(self, device="cuda"):
        self.model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-1.4", trust_remote_code=True)
        self.model.to(device)

        
class AnalyzeStaticBackgroundTask:
    def __init__(
        self,
        foreground_seg_model, 
        point_tracker,
        parameters, 
        output_root: str = "",
    ):
        
        cotracker_grid_size=parameters["cotracker_grid_size"] # 20
        cotracker_threshold=parameters["cotracker_threshold"] # 0.0001
        dynamic_ratio_threshold=parameters["dynamic_ratio_threshold"] # 0.25
        predict_fps=parameters["predict_fps"] # 5)

        self.predict_fps = predict_fps # 5

        # foreground extractor
        if foreground_seg_model is not None:
            self.rmbg_model = foreground_seg_model.model
            self.device = self.rmbg_model.device
        else:
            self.rmbg_model = None
            self.device = 'cuda'
        
        self.rmbg_model_input_size: Tuple[int, int] = [1024, 1024]
        # self.seg_radio_threshold: float = 0.03

        # cotracker
        if point_tracker is not None:
            self.cotracker = point_tracker.model
        else:
            self.cotracker = None
        
        self.cotracker_grid_size = cotracker_grid_size # 15
        self.cotracker_threshold = cotracker_threshold # 0.0001
        self.dynamic_ratio_threshold = dynamic_ratio_threshold # 0.3

        self.output_root = output_root

    @staticmethod
    def _preprocess_image(im: np.ndarray, model_input_size: list) -> torch.Tensor:
        if len(im.shape) < 3:
            im = im[:, :, np.newaxis]
        # orig_im_size=im.shape[0:2]
        im_tensor = torch.tensor(im, dtype=torch.float32).permute(2, 0, 1)
        im_tensor = F.interpolate(
            torch.unsqueeze(im_tensor, 0), size=model_input_size, mode="bilinear"
        )
        image = torch.divide(im_tensor, 255.0)
        image = normalize(image, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0])
        return image

    @staticmethod
    def _postprocess_image(result: torch.Tensor, im_size: list) -> np.ndarray:
        result = torch.squeeze(F.interpolate(result, size=im_size, mode="bilinear"), 0)
        ma = torch.max(result)
        mi = torch.min(result)
        result = (result - mi) / (ma - mi)
        im_array = (result * 255).permute(1, 2, 0).cpu().data.numpy().astype(np.uint8)
        im_array = np.squeeze(im_array)
        return im_array

    def _segment_foreground(self, orig_im):
        # 3) extract the foreground/background
        h, w = orig_im.shape[0:2]
        # # print(f"h, w: ({h}, {w})")  # debug purpose
        if min(h, w) > 1080:
            # save memory
            min_hw = min(h, w)
            new_h = int(h / min_hw * 1080)
            new_w = int(w / min_hw * 1080)
            orig_im = cv2.resize(
                orig_im, (new_w, new_h), interpolation=cv2.INTER_LINEAR
            )
        orig_im_size = orig_im.shape[0:2]
        image = self._preprocess_image(orig_im, self.rmbg_model_input_size).to(
            self.device
        )

        # inference
        # start_time = time.time()  # less than 0.5s for a image
        with torch.no_grad():
            result = self.rmbg_model(image)
        
        # Clear the CUDA cache
        torch.cuda.empty_cache()

        # # print(f"segment foreground time: {(time.time() - start_time):.2f}s")

        # post process
        result_image = self._postprocess_image(result[0][0], orig_im_size)

        # dilate the mask
        kernel = np.ones((5, 5), np.uint8)
        segm_mask = cv2.dilate(result_image, kernel, iterations=5)

        return segm_mask

    def _get_tracks(self, frames, segm_mask, # torch.Size([1, 1, 1080, 1920])
                    grid_query_frame=0, normalize_tracks=True):
        # Use co-tracker to perform tracking
        h, w = frames[0].shape[0:2] # 1080, 1920
        min_hw = min(h, w)
        new_h = int(h / min_hw * 1080)
        new_w = int(w / min_hw * 1080)
        frames = [
            cv2.resize(x, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            for x in frames
        ]
        # # print(f"Resize frames: ({h}, {w}) -> ({new_h}, {new_w})")
        frames = np.array(frames) # (73, 1080, 1920, 3)
        video = torch.from_numpy(frames).to(self.device) # torch.Size(73, 1080, 1920, 3)
        video = video.permute(0, 3, 1, 2)[None].float()  # B T C H W torch.Size([1, 73, 3, 1080, 1920])
        # # print(f"video: {video.shape}")
        del frames  # save memory

        # for normalization
        h, w = video.shape[-2:] # 1080, 1920

        # inference
        torch.cuda.empty_cache()
        # start_time = time.time()  # ~4s for 100-frame video
        with torch.no_grad():
            pred_tracks, pred_visibility = self.cotracker( # torch.Size([1, 73, 152, 2]), torch.Size([1, 73, 152])
                video, # torch.Size([1, 73, 3, 1080, 1920])
                grid_size=self.cotracker_grid_size, # 15
                segm_mask=segm_mask, # torch.Size([1, 1, 1080, 1920])
                grid_query_frame=grid_query_frame, # 36
                backward_tracking=True
            )  # B T N 2,  B T N 1

        # Clear the CUDA cache
        torch.cuda.empty_cache()

        if normalize_tracks:
            pred_tracks[..., 0] /= w
            pred_tracks[..., 1] /= h
        return pred_tracks, pred_visibility

    def check_video_if_static(self, vr):
        fps = vr.get_avg_fps() # 25.0
        total_frames = len(vr) # 361
        step = int(fps / self.predict_fps) # 5
        batch_size = self.predict_fps * 10 # segment=10s

        selected_frame_list_all = list(range(0, total_frames, step)) # [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, ...]
        predict_frame_num = len(selected_frame_list_all) # 73

        selected_frame_list_batches = split_list_with_merge(selected_frame_list_all, batch_size)

        dynamic_cnt = 0

        pred_tracks_diff_list_all = []

        for selected_frame_list in selected_frame_list_batches:
            if len(selected_frame_list) < 3:
                pred_tracks_diff_list = [0.0] * len(selected_frame_list)
                pred_tracks_diff_list_all = pred_tracks_diff_list_all + pred_tracks_diff_list
                continue
            # TODO: anchor frame
            grid_query_frame = len(selected_frame_list) // 2 # 36
            frame_id = selected_frame_list[grid_query_frame] # 180

            # 3) extract the foreground/background
            orig_im = vr[frame_id].asnumpy()  # TODO: which frame # (1080, 1920, 3)
            segm_mask = self._segment_foreground(orig_im) # torch.Size([1, 1, 1080, 1920])

            # extract the background
            segm_mask = torch.from_numpy(255 - segm_mask)[None, None] # torch.Size([1, 1, 1080, 1920])
            segm_mask[segm_mask < 128] = 0 # torch.Size([1, 1, 1080, 1920])
            # # print(f"segm_mask: {segm_mask.shape}")  # debug purpose

            # 4) get the tracks
            frames = vr.get_batch(selected_frame_list).asnumpy() # (73, 1080, 1920, 3)
            pred_tracks, pred_visibility = self._get_tracks( # torch.Size([1, 73, 152, 2]), torch.Size([1, 73, 152])
                frames, segm_mask,
                grid_query_frame
            )

            """
            Check if the background is static based on the tracks and visibility
            """
            # B T N 2,  B T N 1
            pred_tracks = pred_tracks.to("cpu") # torch.Size([1, 73, 152, 2])
            pred_visibility = pred_visibility.to("cpu") # torch.Size([1, 73, 152])
            # # print(f"pred_tracks: {pred_tracks.shape}")
            # # print(f"pred_visibility: {pred_visibility.shape}")

            assert torch.all(
                pred_visibility[0][grid_query_frame]
            ), "The segmented frame should be fully visible"
            pred_tracks_0 = pred_tracks[0][grid_query_frame] # torch.Size([152, 2])

            
            pred_tracks_diff_list = []

            for i in range(0, pred_tracks.shape[1]):
                pred_tracks_i = pred_tracks[0][i] # torch.Size([152, 2])
                pred_visibility_i = pred_visibility[0][i] # torch.Size([152])
    
                # extract the visible tracks
                pred_tracks_0_visible = pred_tracks_0[pred_visibility_i] # torch.Size([25, 2])
                pred_tracks_i_visible = pred_tracks_i[pred_visibility_i] # torch.Size([25, 2])
                # normalize the tracks movement
                pred_tracks_diff = pred_tracks_i_visible - pred_tracks_0_visible

                pred_tracks_diff = (pred_tracks_diff**2).mean().item() # 0.03319702297449112
                pred_tracks_diff_list.append(pred_tracks_diff)

                if pred_tracks_diff > self.cotracker_threshold:
                    dynamic_cnt += 1

            pred_tracks_diff_list_all = pred_tracks_diff_list_all + pred_tracks_diff_list

        dynamic_ratio = dynamic_cnt / predict_frame_num
        # # print(f"dynamic_ratio: {dynamic_ratio:.4f}")  # debug purpose

        return dynamic_ratio < self.dynamic_ratio_threshold, pred_tracks_diff_list_all

    def run(self, vr):
        is_static, pred_tracks_diff_list_all = self.check_video_if_static(vr)

        return {"static_background": {"is_static": is_static, 
                                      "pred_tracks_diff_list": pred_tracks_diff_list_all, 
                                      "params": {"cotracker_grid_size": self.cotracker_grid_size,
                                                 "cotracker_threshold": self.cotracker_threshold,
                                                 "dynamic_ratio_threshold": self.dynamic_ratio_threshold,
                                                 "predict_fps": self.predict_fps
                                                 }
                                    }
                }
        
if __name__ == "__main__":

    # 初始化时传入
    foreground_seg_model = ForegroundSegmentor()
    task = AnalyzeStaticBackgroundTask(
        foreground_seg_model=foreground_seg_model,
        point_tracker=PointTracker(),
        parameters={
            "cotracker_grid_size": 15,
            "cotracker_threshold": 0.0001,
            "dynamic_ratio_threshold": 0.3,
            "predict_fps": 25
        },
        output_root=""
    )

    vr = VideoReader("/mnt/weka/st_workspace/video-dit-ait2v_0120/visual/DEBUG_generated_video_0_2.mp4")
    result = task.run(vr)["static_background"]["pred_tracks_diff_list"]
    diff = sum(result) / len(result)
    print(diff)