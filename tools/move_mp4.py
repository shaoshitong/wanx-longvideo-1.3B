import os
import sys
import shutil
import re

def get_max_index(target_dir):
    # 匹配类似 0000001.mp4 的文件名
    pattern = re.compile(r"(\d{7})\.mp4$")
    max_index = 0
    for fname in os.listdir(target_dir):
        match = pattern.match(fname)
        if match:
            idx = int(match.group(1))
            if idx > max_index:
                max_index = idx
    return max_index

def main(src_dir, tgt_dir):
    if not os.path.isdir(src_dir):
        print(f"源文件夹不存在: {src_dir}")
        return
    if not os.path.isdir(tgt_dir):
        os.makedirs(tgt_dir, exist_ok=True)

    # 递归获取所有mp4文件（包含子目录）
    mp4_files = []
    for root, dirs, files in os.walk(src_dir):
        for f in files:
            if f.lower().endswith('.mp4'):
                mp4_files.append(os.path.join(root, f))
    mp4_files.sort()  # 可选：按路径排序

    for i, src_path in enumerate(mp4_files, 1):
        src_name = os.path.basename(src_path)
        new_name = f"{src_name}"
        tgt_path = os.path.join(tgt_dir, new_name)
        print(f"移动 {src_path} -> {tgt_path}")
        shutil.move(src_path, tgt_path)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python move_and_rename_mp4.py <源文件夹> <目标文件夹>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])