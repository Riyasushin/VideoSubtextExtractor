import os
import json
import whisper

# 📦 模型缓存到当前目录（或固定路径）
os.environ["TORCH_HOME"] = os.path.abspath(".")

print("💾 模型会下载到:", os.environ["TORCH_HOME"])
model = whisper.load_model("small")
print("💾 模型加载完毕")

video_path = "in.mp4"  # 输入视频路径
result = model.transcribe(video_path, fp16=False)

# ✅ 保存原始识别结果，方便分析
with open("result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("🧾 识别结果已保存: result.json")

# ✅ 将识别结果转换成 SRT 格式
def format_timestamp(seconds: float) -> str:
    ms = int((seconds - int(seconds)) * 1000)
    h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

srt_lines = []
for i, seg in enumerate(result["segments"], start=1):
    start = format_timestamp(seg["start"])
    end = format_timestamp(seg["end"])
    text = seg["text"].strip()
    srt_lines.append(f"{i}\n{start} --> {end}\n{text}\n")

srt_content = "\n".join(srt_lines)
with open("subtitles.srt", "w", encoding="utf-8") as f:
    f.write(srt_content)

print("✅ 字幕文件生成完成: subtitles.srt")

# ✅ 将字幕合成进视频
os.system(f'ffmpeg -i "{video_path}" -vf subtitles=subtitles.srt "output.mp4"')
print("🎬 输出视频: output.mp4")
