import os
import re
import json
from yt_dlp import YoutubeDL
import whisper

def _sanitize_filename(name: str) -> str:
    """清理非法文件名字符"""
    return re.sub(r'[\\/*?:"<>|]', '_', name)


def _srt_to_txt(srt_path: str, txt_path: str):
    """将 .srt 文件转换为纯文本"""
    with open(srt_path, 'r', encoding='utf-8') as f:
        srt_content = f.read()
    text = re.sub(r'\d+\s*\n\d{2}:\d{2}:\d{2},\d{3} --> .*?\n', '', srt_content)
    text = re.sub(r'\n+', '\n', text).strip()
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"📝 已保存纯文本字幕: {txt_path}")


def _format_timestamp(seconds: float) -> str:
    ms = int((seconds - int(seconds)) * 1000)
    h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def generate_subtitles_with_whisper(video_path: str, output_dir: str, model_name="small"):
    """使用 Whisper 自动识别音频，生成字幕与纯文本"""
    print("💾 模型会下载到当前目录")
    os.environ["TORCH_HOME"] = os.path.abspath(".")

    model = whisper.load_model(model_name, device='cuda') # XXX cuda here
    print("💾 模型加载完毕")

    result = model.transcribe(video_path, fp16=False)

    # 保存 JSON
    json_path = os.path.join(output_dir, "transcript.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"🧾 识别结果已保存: {json_path}")

    # 生成 SRT
    srt_path = os.path.join(output_dir, "subtitles.srt")
    srt_lines = []
    for i, seg in enumerate(result["segments"], start=1):
        start = _format_timestamp(seg["start"])
        end = _format_timestamp(seg["end"])
        text = seg["text"].strip()
        srt_lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_lines))
    print(f"✅ 自动字幕生成完成: {srt_path}")

    # 生成纯文本
    txt_path = os.path.join(output_dir, "transcript.txt")
    _srt_to_txt(srt_path, txt_path)


def download_bilibili_video(url: str, output_dir="./downloads"):
    """下载 bilibili 视频，如无字幕则自动生成"""
    os.makedirs(output_dir, exist_ok=True)

    ydl_opts = {
        'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'format': 'bestvideo+bestaudio/best',
        'writesubtitles': True,
        'subtitleslangs': ['zh-CN', 'zh-Hans', 'zh-Hant'],
        'subtitlesformat': 'srt',
        'writeautomaticsub': False,
        'continuedl': True,
        'retries': 10,
        'fragment_retries': 10,
        'nopart': True,
        'quiet': True,
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_title = _sanitize_filename(info.get('title', 'video'))
        video_path = os.path.join(output_dir, f"{video_title}.mp4")

        # 新建专属文件夹
        video_folder = os.path.join(output_dir, video_title)
        os.makedirs(video_folder, exist_ok=True)

        # 移动视频文件到该文件夹
        new_video_path = os.path.join(video_folder, f"{video_title}.mp4")
        if os.path.exists(video_path):
            os.rename(video_path, new_video_path)
            print(f"✅ 视频下载完成: {new_video_path}")

        # 检查字幕文件
        subtitle_file = None
        for f in os.listdir(output_dir):
            if f.startswith(video_title) and f.endswith('.srt'):
                subtitle_file = os.path.join(output_dir, f)
                break

        if subtitle_file:
            new_sub_path = os.path.join(video_folder, "subtitles.srt")
            os.rename(subtitle_file, new_sub_path)
            print(f"💬 官方字幕存在: {new_sub_path}")

            txt_path = os.path.join(video_folder, "subtitles.txt")
            _srt_to_txt(new_sub_path, txt_path)
        else:
            print("⚠️ 无字幕文件，启动 Whisper 自动识别 ...")
            generate_subtitles_with_whisper(new_video_path, video_folder)


if __name__ == "__main__":
    url = input()
    download_bilibili_video(url)
