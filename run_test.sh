sbatch --chdir=/data/user/sshao213/lc_workspace/wanx-longvideo-sst/wanx-dmd-v2 \
    --exclusive --nodes=1 --gres=gpu:8 --ntasks-per-node=8 \
    --cpus-per-task=4 --nodelist=ACD1-[8]\
    -p shaoshitong_rent \
    -o slurm_infer-%j.txt -e slurm_infer-%j.txt \
    scripts/slurm_multi_yt_inf.sh \
    test.py \
    /data/user/sshao213/lc_workspace/wanx-longvideo-sst/wanx-dmd-v2/configs/test/a_fuguang_dmd_long_video_human_data.yaml\
    None \
    8 \
    1 \
    en \
    540P \
    t2v \
    13287