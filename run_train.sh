sbatch --chdir=/data/user/sshao213/st_workspace/wanx-dmd-v2-1.3B \
    --exclusive --nodes=1 --gres=gpu:8 --ntasks-per-node=8 \
    --nodelist=ACD1-[6] \
    --cpus-per-task=2 \
    -p shaoshitong_rent \
    -o slurm-%j.txt -e slurm-%j.txt \
    scripts/slurm_multi_yt.sh.bak \
    train.py \
    /data/user/sshao213/st_workspace/wanx-dmd-v2-1.3B/configs/train/long_video_short_window.yaml \
    8 \
    1