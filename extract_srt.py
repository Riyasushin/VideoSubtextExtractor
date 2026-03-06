import os
import json
import whisper


def json_to_original_line_break(json_path, text_path):
    """
    严格按照JSON中segments数组的原始分段分行
    每个segments[i].text单独作为一行
    """
    try:
        # 读取JSON数据
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 检查是否存在segments字段
        if "segments" not in data:
            raise ValueError("JSON中未找到'segments'字段，无法按原始分法分行")
        
        segments = data["segments"]
        if not isinstance(segments, list):
            raise ValueError("'segments'必须是数组格式")
        
        # 提取每个segment的text，按顺序拼接（每个text单独一行）
        lines = []
        for seg in segments:
            if "text" in seg:
                lines.append(seg["text"])
            else:
                print(f"警告：segments中存在无'text'字段的对象，已跳过")
        
        if not lines:
            raise ValueError("未从segments中提取到有效text内容")
        
        # 用换行符连接所有行，保持原始分段
        formatted_text = "\n".join(lines)
        
        # 写入文件
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(formatted_text)
        
        print(f"已按原始分法分行，结果保存至：{text_path}")
    
    except FileNotFoundError:
        print(f"错误：文件 {json_path} 不存在")
    except json.JSONDecodeError:
        print(f"错误：{json_path} 不是有效的JSON格式")
    except Exception as e:
        print(f"处理失败：{str(e)}")



# ✅ 将识别结果转换成 SRT 格式
def format_timestamp(seconds: float) -> str:
    ms = int((seconds - int(seconds)) * 1000)
    h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"



# 📦 模型缓存到当前目录（或固定路径）
os.environ["TORCH_HOME"] = os.path.abspath(".")


def deal_with_video(video_path):
    # print("💾 模型会下载到:", os.environ["TORCH_HOME"])
    model = whisper.load_model("medium", device='cuda')
    print("💾 模型加载完毕")

    result = model.transcribe(video_path, fp16=False)

    # ✅ 保存原始识别结果，方便分析
    json_path = video_path[:-4] + '.json'
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"🧾 识别结果已保存: {json_path}")
    
    srt_lines = []
    for i, seg in enumerate(result["segments"], start=1):
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        text = seg["text"].strip()
        srt_lines.append(f"{i}\n{start} --> {end}\n{text}\n")

    srt_content = "\n".join(srt_lines)
    subtitles_path = video_path[:-4] + '.srt'
    with open(subtitles_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    print(f"✅ 字幕文件生成完成: {subtitles_path}")
    
    output_text = json_path[:-4] + ".txt"
    json_to_original_line_break(json_path, output_text)
    
    print(f"✅ 字幕txt生成完成: {output_text}")
    
    
    

# # ✅ 将字幕合成进视频
# os.system(f'ffmpeg -i "{video_path}" -vf subtitles=subtitles.srt "output.mp4"')
# print("🎬 输出视频: output.mp4")

video_path = "in.mp4"  # 输入视频路径
deal_with_video(video_path)