from src.util.ffmpeg_util import get_vid_wav, get_vid_mp3, get_wav_vocal
from src.util.audio_processing_util import get_tracks_synced
from pathlib import Path
from src.util.util import to_np
import numpy as np 


class ExtractAudioTask:
    def __init__(self, model):
        self.name = "extract"
        self.dependencies = []

        self.model = model  # demucs model

    def run(self, video_path, audio_out_path, av_sync_parameters):
        if av_sync_parameters["demucs_audio"]:
            tmp_wav_path = str(audio_out_path).replace(".wav", "_full.wav")
            get_vid_wav(video_path, tmp_wav_path)
            get_wav_vocal(self.model, tmp_wav_path, vocals_path=audio_out_path)
        else:
            get_vid_wav(video_path, audio_out_path)


class AudioSyncDetectionTask:
    def __init__(self, model):
        self.name = "sync_detection"
        self.dependencies = ["resample", "extract", "track_face"]

        self.model = model  # syncdet model

    def run(self, cap, tracks, av_sync_parameters, ffmpeg_parameters, audio_path):
        tracks_synced = get_tracks_synced(
            cap,
            tracks,
            self.model,
            av_sync_parameters,
            ffmpeg_parameters,
            audio_path,
        )
        one_track_synced = any(
            [track["meets_thresh"] for track in tracks_synced.values()]
        )

        return {"tracks_synced": tracks_synced}, one_track_synced


class AudioFeatureTask:
    def __init__(self, model, audio_out_dir):
        self.name = "audio_feature"
        self.dependencies = ["extract"]

        self.model = model  # wav2vec model
        self.audio_out_dir = audio_out_dir

    def run(self, audio_path, audio_feature_parameters, metadata, audio_feature_out_path, one_track_synced, override_audio_root=None):
        if one_track_synced:
            wav_feature = self.model.forward(
                audio_path,
                only_last_features=audio_feature_parameters["only_last_features"],
            )

            np.savez_compressed(audio_feature_out_path, to_np(wav_feature))

            if override_audio_root is not None:
                metadata["path_to_audio_feature"] = str(Path(audio_feature_out_path).relative_to(Path(override_audio_root)))
            else:
                metadata["path_to_audio_feature"] = str(Path(audio_feature_out_path).relative_to(Path(self.audio_out_dir)))

            metadata["audio_feature_type"] = audio_feature_parameters["audio_feature_type"]
        return metadata