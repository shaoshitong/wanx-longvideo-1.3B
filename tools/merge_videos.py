import os
import cv2
import numpy as np
import ffmpeg
from typing import List

def blend_frames(frame1, frame2, weight):
    """Blend two frames using linear interpolation"""
    # return cv2.addWeighted(frame1, 1-weight, frame2, weight, 0)
    return frame2

def merge_videos(video_paths: List[str], audio_path: str, overlap_frames: int, output_path: str):
    """
    Merge multiple videos with overlap blending and audio using ffmpeg
    
    Args:
        video_paths: List of paths to input videos
        audio_path: Path to the audio file to be used
        overlap_frames: Number of frames to overlap between videos
        output_path: Path to save merged video
    """
    if not video_paths:
        raise ValueError("No video paths provided")
        
    # Get first video properties
    cap = cv2.VideoCapture(video_paths[0])
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    import imageio

    # Initialize video writer for temporary video without audio
    temp_video_path = "tmp_merged.mp4"
    out = imageio.get_writer(temp_video_path, fps=fps)

    # Track total frames written for audio timing
    total_frames = 0
    prev_frames = []

    for i, video_path in enumerate(video_paths):
        frames = []
        
        # Read all frames from current video
        with imageio.get_reader(video_path) as cap:
            for idx, frame in enumerate(cap):
                frames.append(frame)


        # Handle overlap blending with previous video
        
        if i > 0 and overlap_frames > 0:
            print(f"Start blending clip: {i}")
            # Replace original frames with blended frames
            for j in range(overlap_frames):
                weight = j / overlap_frames
                frames[j] = blend_frames(prev_frames[-overlap_frames+j], frames[j], weight)
            
            # Write all frames including blended ones
            if i == len(video_paths)-1:
                for idx, frame in enumerate(frames):
                    out.append_data(frame)
                    total_frames += 1
                    print(f"Writing frame: {total_frames-1}")
            else:
                for idx, frame in enumerate(frames):
                    if idx < len(frames)-overlap_frames:
                        out.append_data(frame)
                        total_frames += 1
                        print(f"Writing frame: {total_frames-1}")
                    else:
                        break
        else:
            # Write all frames for first video
            print(f"Start writing clip: {i}")
            for idx, frame in enumerate(frames):
                if idx < len(frames)-overlap_frames:
                    out.append_data(frame)
                    total_frames += 1
                    print(f"Writing frame: {total_frames-1}")
                else:
                    break
                
        prev_frames = frames

    out.close()
    
    # Prepare ffmpeg inputs
    video_input = ffmpeg.input(temp_video_path)
    
    # Create complex filter for audio mixing
    audio_input = ffmpeg.input(audio_path).audio

    # Get the duration of the video to clip the audio
    video_duration = total_frames / fps
    print(f"video_duration: {video_duration}")
    audio_input = audio_input.filter_('atrim', duration=video_duration)

    # Combine video and mixed audio
    output = ffmpeg.output(
        video_input,
        audio_input,
        output_path,
        vcodec='copy',
        acodec='aac'
    )
    
    # Run ffmpeg
    output.overwrite_output().run(capture_stdout=True, capture_stderr=True)
    # Cleanup temp file
    # os.remove(temp_video_path)

if __name__ == "__main__":
    # python /mnt/weka/jt_workspace/code/video-dit/tools/merge_videos.py
    video_paths = [
        "/mnt/weka/jt_workspace/code/video-dit/outputs/inference/stage_0120_newWeights_AdaFMLoss_audioOnlyMoreMLP_2e-5_long/epoch=0-step=1250.pth/test_standup_2_id-0youtuber03_repeat-0_clip-0_emaTrue_gaudio_6.0_gtext_3.0_start_time_0.000_end_time_3.375.mp4",
        "/mnt/weka/jt_workspace/code/video-dit/outputs/inference/stage_0120_newWeights_AdaFMLoss_audioOnlyMoreMLP_2e-5_long/epoch=0-step=1250.pth/test_standup_2_id-0youtuber03_repeat-0_clip-1_emaTrue_gaudio_6.0_gtext_3.0_start_time_2.500_end_time_5.875.mp4",
        "/mnt/weka/jt_workspace/code/video-dit/outputs/inference/stage_0120_newWeights_AdaFMLoss_audioOnlyMoreMLP_2e-5_long/epoch=0-step=1250.pth/test_standup_2_id-0youtuber03_repeat-0_clip-2_emaTrue_gaudio_6.0_gtext_3.0_start_time_5.000_end_time_8.375.mp4", 
    ]
    audio_path = "/mnt/weka/test_data/widescreen/youtuber03.wav"  # Specify the audio path here
    merge_videos(video_paths, audio_path, overlap_frames=21, output_path="/mnt/weka/jt_workspace/code/video-dit/tmp_data/outputs_recombine.mp4")


