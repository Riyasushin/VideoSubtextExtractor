import re
from pathlib import Path

import torch
import whisper


def _sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)


def transcribe_one_mp4(
    model,
    mp4_path: Path,
    output_dir: Path,
    language: str = "zh",
    beam_size: int = 5,
    initial_prompt: str | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = _sanitize_filename(mp4_path.stem)
    txt_path = output_dir / f"{stem}.txt"

    print(f"\n🎬 处理: {mp4_path.name}")

    # 重点：普通话中文更稳的设置
    result = model.transcribe(
        str(mp4_path),
        task="transcribe",
        language=language,        # 强制中文
        beam_size=beam_size,      # 更稳但更慢
        fp16=False,               # 更稳（避免某些显卡/驱动下 fp16 波动）
        initial_prompt=initial_prompt,
        condition_on_previous_text=True,
        verbose=False,
    )

    text = "\n".join(seg["text"].strip() for seg in result.get("segments", [])).strip()
    txt_path.write_text(text + ("\n" if text else ""), encoding="utf-8")
    print(f"📝 已生成: {txt_path}")
    return txt_path


def batch_transcribe_folder(
    input_dir: str,
    model_name: str = "medium",
    output_dir: str | None = None,
    language: str = "zh",
    beam_size: int = 5,
    initial_prompt: str | None = None,
):
    in_dir = Path(input_dir).expanduser().resolve()
    if not in_dir.exists() or not in_dir.is_dir():
        raise ValueError(f"输入路径不是有效文件夹: {in_dir}")

    out_dir = Path(output_dir).expanduser().resolve() if output_dir else in_dir

    mp4_files = sorted([*in_dir.glob("*.mp4"), *in_dir.glob("*.MP4")])
    if not mp4_files:
        print(f"⚠️ 未找到 mp4: {in_dir}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"💾 加载 Whisper 模型 ({model_name}) 到 {device} ...")
    model = whisper.load_model(model_name, device=device)
    print("✅ 模型加载完毕，开始批量识别 ...")

    for mp4 in mp4_files:
        try:
            transcribe_one_mp4(
                model,
                mp4,
                out_dir,
                language=language,
                beam_size=beam_size,
                initial_prompt=initial_prompt,
            )
        except torch.cuda.OutOfMemoryError as e:
            print(f"❌ OOM: {mp4.name}\n   {e}")
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ 处理失败: {mp4.name}\n   错误: {e}")

    print("\n✅ 批量处理完成！")


if __name__ == "__main__":
    folder = "SocialDevelopmentTheory"

    # 普通话为主：提示词可以提升标点和专有名词的一致性（可选但推荐）
    prompt = "以下为中文普通话内容，请保留英文的专业术语并且尽量准确转写并添加合适标点。"

    batch_transcribe_folder(
        folder,
        model_name="medium",
        language="zh",
        beam_size=5,
        initial_prompt=prompt,
    )

   