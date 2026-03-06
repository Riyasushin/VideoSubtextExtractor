#!/usr/bin/env python3
"""
Video Pipeline: 下载与转录流水线 (通信与计算分离)
实现 IO(下载) 与 GPU(转录) 的并行处理

特性：
- 双队列架构：URL队列 → 下载器 → 视频队列 → GPU转录器
- 断点续传：自动保存状态，重启后恢复
- 优雅终止：Ctrl+C 后完成当前任务再退出
- 自动清理：中断后清理临时文件
- 错误重试：指数退避重试策略
"""

import os
import re
import json
import time
import signal
import uuid
import atexit
import shutil
import threading
from pathlib import Path
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, List, Dict, Set
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import torch
import whisper
from yt_dlp import YoutubeDL


# ============ 配置 ============

class Config:
    """流水线配置"""
    MAX_CONCURRENT_DOWNLOADS = 2      # 并发下载数
    VIDEO_QUEUE_MAXSIZE = 3           # 视频队列上限（流量控制）
    DOWNLOAD_RETRY_LIMIT = 3          # 下载重试次数
    TRANSCRIBE_RETRY_LIMIT = 2        # 转录重试次数
    CHECKPOINT_INTERVAL = 60          # 状态保存间隔（秒）
    CHECKPOINT_FILE = ".pipeline_state.json"  # 隐藏文件
    MODEL_NAME = "medium"
    DEVICE = "cuda"                   # 强制 CUDA
    OUTPUT_BASE_DIR = "./downloads"
    MIN_FREE_SPACE_GB = 5.0
    
    # 临时文件清理模式
    CLEANUP_ON_EXIT = True
    CLEANUP_PART_FILES = True


# ============ 状态定义 ============

class TaskStatus(Enum):
    PENDING = "pending"
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    TRANSCRIBING = "transcribing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class VideoTask:
    """单个视频任务 - 使用不可变ID确保一致性"""
    task_id: str
    url: str
    status: TaskStatus = TaskStatus.PENDING
    video_path: Optional[str] = None
    title: Optional[str] = None
    error_msg: Optional[str] = None
    retry_count: int = 0
    created_at: float = field(default_factory=time.time)
    started_download_at: Optional[float] = None
    finished_download_at: Optional[float] = None
    started_transcribe_at: Optional[float] = None
    finished_transcribe_at: Optional[float] = None
    
    def to_dict(self) -> dict:
        """序列化"""
        d = asdict(self)
        d['status'] = self.status.value
        return d
    
    @classmethod
    def from_dict(cls, data: dict) -> 'VideoTask':
        """反序列化"""
        data = data.copy()
        data['status'] = TaskStatus(data['status'])
        return cls(**data)


# ============ 工具函数 ============

def sanitize_filename(name: str) -> str:
    """清理非法文件名字符"""
    return re.sub(r'[\\/*?:"<>|]', '_', name)


def format_timestamp(seconds: float) -> str:
    """格式化时间戳为 SRT 时间"""
    ms = int((seconds - int(seconds)) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def check_disk_space(path: str, min_gb: float) -> bool:
    """检查磁盘空间"""
    try:
        stat = os.statvfs(path)
        free_gb = (stat.f_bavail * stat.f_frsize) / (1024**3)
        return free_gb >= min_gb
    except Exception:
        return False


def cleanup_temp_files(directory: str):
    """清理临时文件（.part, .ytdl等）"""
    patterns = ['*.part', '*.part-Frag*', '*.ytdl', '*.temp']
    removed = 0
    for pattern in patterns:
        for f in Path(directory).glob(pattern):
            try:
                f.unlink()
                removed += 1
            except Exception:
                pass
    if removed > 0:
        print(f"🧹 清理 {removed} 个临时文件")


# ============ 状态管理器 ============

class StateManager:
    """线程安全的任务状态管理"""
    
    def __init__(self):
        self._lock = threading.RLock()
        self._tasks: Dict[str, VideoTask] = {}
        self._modified = False
        self._last_save = 0
        self._load()
    
    def _load(self):
        """加载状态"""
        if os.path.exists(Config.CHECKPOINT_FILE):
            try:
                with open(Config.CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for tid, task_dict in data.items():
                        self._tasks[tid] = VideoTask.from_dict(task_dict)
                print(f"📂 已恢复 {len(self._tasks)} 个任务")
            except Exception as e:
                print(f"⚠️ 状态加载失败: {e}")
    
    def save(self, force: bool = False):
        """保存状态（带节流）"""
        with self._lock:
            if not force and not self._modified:
                return
            if not force and time.time() - self._last_save < 5:
                return  # 最少5秒间隔
            
            try:
                data = {tid: t.to_dict() for tid, t in self._tasks.items()}
                temp_file = Config.CHECKPOINT_FILE + ".tmp"
                with open(temp_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                os.replace(temp_file, Config.CHECKPOINT_FILE)
                self._modified = False
                self._last_save = time.time()
            except Exception as e:
                print(f"❌ 状态保存失败: {e}")
    
    def add(self, task: VideoTask) -> str:
        """添加任务，返回task_id"""
        with self._lock:
            # 深拷贝存储，防止外部修改影响内部状态
            self._tasks[task.task_id] = VideoTask.from_dict(task.to_dict())
            self._modified = True
            return task.task_id
    
    def update(self, task_id: str, **kwargs):
        """更新任务字段"""
        with self._lock:
            if task_id in self._tasks:
                for key, value in kwargs.items():
                    setattr(self._tasks[task_id], key, value)
                self._modified = True
    
    def get(self, task_id: str) -> Optional[VideoTask]:
        """获取任务（返回副本，避免外部修改）"""
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                # 返回深拷贝，防止外部修改影响队列中的对象
                return VideoTask.from_dict(task.to_dict())
            return None
    
    def get_pending(self) -> List[VideoTask]:
        """获取待处理任务"""
        with self._lock:
            return [
                VideoTask.from_dict(t.to_dict())
                for t in self._tasks.values()
                if t.status in (TaskStatus.PENDING, TaskStatus.DOWNLOADED, TaskStatus.FAILED)
            ]
    
    def stats(self) -> Dict[TaskStatus, int]:
        """获取统计"""
        with self._lock:
            result = {status: 0 for status in TaskStatus}
            for t in self._tasks.values():
                result[t.status] += 1
            return result
    
    def all_completed(self) -> bool:
        """检查是否全部完成"""
        with self._lock:
            for t in self._tasks.values():
                if t.status not in (TaskStatus.COMPLETED, TaskStatus.CANCELLED, TaskStatus.FAILED):
                    return False
            return len(self._tasks) > 0


# ============ 下载工作器 ============

class DownloadWorker:
    """IO密集型下载器 - 处理 URL队列 → 视频队列"""
    
    def __init__(self, state: StateManager, video_queue: Queue, stop_event: threading.Event):
        self.state = state
        self.video_queue = video_queue
        self.stop_event = stop_event
        self.executor = ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT_DOWNLOADS)
        self._active_tasks: Dict[str, threading.Event] = {}  # 用于取消单个任务
        self._lock = threading.Lock()
    
    def _download(self, task_id: str) -> bool:
        """下载单个URL，返回是否成功加入视频队列"""
        # 获取最新状态
        task = self.state.get(task_id)
        if not task or self.stop_event.is_set():
            return False
        
        # 检查是否需要重试
        if task.status == TaskStatus.FAILED and task.retry_count >= Config.DOWNLOAD_RETRY_LIMIT:
            return False
        
        # 创建取消事件
        cancel_event = threading.Event()
        with self._lock:
            self._active_tasks[task_id] = cancel_event
        
        try:
            self.state.update(task_id, 
                            status=TaskStatus.DOWNLOADING,
                            started_download_at=time.time(),
                            error_msg=None)
            
            print(f"⬇️  [{task_id[:8]}] 开始下载: {task.url[:60]}...")
            
            ydl_opts = {
                'outtmpl': os.path.join(Config.OUTPUT_BASE_DIR, '%(title)s.%(ext)s'),
                'merge_output_format': 'mp4',
                'format': 'bestvideo[height<=1080]+bestaudio/best[height<=1080]/best',
                'writesubtitles': True,
                'subtitleslangs': ['zh-CN', 'zh-Hans', 'zh-Hant'],
                'subtitlesformat': 'srt',
                'writeautomaticsub': False,
                'continuedl': True,
                'retries': 3,
                'fragment_retries': 5,
                'quiet': True,
                'noplaylist': False,
                'progress_hooks': [lambda d: self._progress_hook(d, cancel_event)],
            }
            
            # 执行下载
            with YoutubeDL(ydl_opts) as ydl:
                try:
                    info = ydl.extract_info(task.url, download=True)
                except Exception as e:
                    if cancel_event.is_set():
                        raise InterruptedError("用户取消")
                    raise
                
                entries = info.get("entries", [info])
                processed = 0
                
                for entry in entries:
                    if self.stop_event.is_set() or cancel_event.is_set():
                        raise InterruptedError("用户取消")
                    
                    video_title = sanitize_filename(entry.get('title', 'video'))
                    p_index = entry.get("playlist_index")
                    if p_index:
                        video_title = f"{video_title}_P{p_index:02d}"
                    
                    # 获取下载路径
                    video_path = None
                    if entry.get('requested_downloads'):
                        video_path = entry['requested_downloads'][0]['filepath']
                    else:
                        # 推测路径
                        ext = entry.get('ext', 'mp4')
                        video_path = os.path.join(Config.OUTPUT_BASE_DIR, f"{video_title}.{ext}")
                    
                    if not video_path or not os.path.exists(video_path):
                        print(f"⚠️  [{task_id[:8]}] 文件未找到: {video_path}")
                        continue
                    
                    # 创建目标目录（使用锁防止竞争）
                    video_folder = os.path.join(Config.OUTPUT_BASE_DIR, video_title)
                    os.makedirs(video_folder, exist_ok=True)
                    
                    new_video_path = os.path.join(video_folder, os.path.basename(video_path))
                    
                    # 移动视频文件
                    if os.path.exists(new_video_path):
                        os.remove(new_video_path)
                    shutil.move(video_path, new_video_path)
                    
                    # 查找字幕文件
                    subtitle_files = [
                        f for f in os.listdir(Config.OUTPUT_BASE_DIR)
                        if f.startswith(video_title) and f.endswith('.srt')
                    ]
                    
                    has_subtitle = False
                    for sub_file in subtitle_files:
                        sub_path = os.path.join(Config.OUTPUT_BASE_DIR, sub_file)
                        new_sub_path = os.path.join(video_folder, "subtitles.srt")
                        if os.path.exists(new_sub_path):
                            os.remove(new_sub_path)
                        shutil.move(sub_path, new_sub_path)
                        has_subtitle = True
                    
                    # 创建子任务（用于多P视频）
                    sub_task_id = task_id if len(entries) == 1 else f"{task_id}_p{processed}"
                    
                    if has_subtitle:
                        # 已有字幕，标记完成
                        self.state.update(sub_task_id,
                                        status=TaskStatus.COMPLETED,
                                        video_path=new_video_path,
                                        title=video_title,
                                        finished_download_at=time.time())
                        print(f"✅  [{sub_task_id[:8]}] 下载完成(有字幕): {video_title}")
                    else:
                        # 需要转录，加入视频队列
                        self.state.update(sub_task_id,
                                        status=TaskStatus.DOWNLOADED,
                                        video_path=new_video_path,
                                        title=video_title,
                                        finished_download_at=time.time())
                        
                        # 复制一份任务入队（避免引用问题）
                        transcribe_task = VideoTask(
                            task_id=sub_task_id,
                            url=task.url,
                            status=TaskStatus.DOWNLOADED,
                            video_path=new_video_path,
                            title=video_title
                        )
                        
                        # 流量控制：队列满时等待
                        while self.video_queue.qsize() >= Config.VIDEO_QUEUE_MAXSIZE:
                            if self.stop_event.is_set():
                                raise InterruptedError("用户取消")
                            time.sleep(0.5)
                        
                        self.video_queue.put(transcribe_task)
                        print(f"✅  [{sub_task_id[:8]}] 下载完成，加入转录队列: {video_title}")
                    
                    processed += 1
                
                return True
                
        except InterruptedError:
            print(f"⏹️  [{task_id[:8]}] 下载已取消")
            self.state.update(task_id, status=TaskStatus.CANCELLED)
            return False
            
        except Exception as e:
            error_msg = str(e)
            print(f"❌  [{task_id[:8]}] 下载失败: {error_msg[:100]}")
            
            # 重试逻辑
            task = self.state.get(task_id)
            if task and task.retry_count < Config.DOWNLOAD_RETRY_LIMIT:
                new_retry = task.retry_count + 1
                self.state.update(task_id,
                                status=TaskStatus.PENDING,
                                retry_count=new_retry,
                                error_msg=f"Retry {new_retry}: {error_msg}")
                time.sleep(2 ** new_retry)  # 指数退避
                return self._download(task_id)  # 递归重试
            else:
                self.state.update(task_id, status=TaskStatus.FAILED, error_msg=error_msg)
                return False
        finally:
            with self._lock:
                self._active_tasks.pop(task_id, None)
            # 清理临时文件
            if Config.CLEANUP_PART_FILES:
                cleanup_temp_files(Config.OUTPUT_BASE_DIR)
    
    def _progress_hook(self, d: dict, cancel_event: threading.Event):
        """下载进度回调"""
        if cancel_event.is_set():
            raise InterruptedError("用户取消")
        
        if d['status'] == 'downloading':
            # 可以在这里打印进度
            pass
        elif d['status'] == 'error':
            print(f"⚠️  下载错误: {d.get('error', 'Unknown')}")
    
    def start(self, url_queue: Queue):
        """启动下载工作池"""
        def worker():
            while not self.stop_event.is_set():
                try:
                    task = url_queue.get(timeout=1)
                    if task is None:  # 终止信号
                        url_queue.put(None)  # 传递给其他worker
                        break
                    
                    # 磁盘空间检查
                    if not check_disk_space(Config.OUTPUT_BASE_DIR, Config.MIN_FREE_SPACE_GB):
                        print("⚠️ 磁盘空间不足，等待...")
                        url_queue.put(task)  # 重新入队
                        time.sleep(5)
                        continue
                    
                    self._download(task.task_id)
                    
                except Empty:
                    continue
                except Exception as e:
                    print(f"❌ 下载工作器错误: {e}")
        
        # 启动多个工作线程
        self._threads = []
        for i in range(Config.MAX_CONCURRENT_DOWNLOADS):
            t = threading.Thread(target=worker, name=f"DownloadWorker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
    
    def stop(self):
        """优雅停止"""
        print("⏹️  停止下载工作器...")
        # 取消所有进行中的任务
        with self._lock:
            for event in self._active_tasks.values():
                event.set()
        
        self.executor.shutdown(wait=False)
        # 等待线程结束
        for t in self._threads:
            t.join(timeout=2)


# ============ GPU转录工作器 ============

class TranscribeWorker:
    """计算密集型 GPU 转录器 - 单线程独占 GPU"""
    
    def __init__(self, state: StateManager, stop_event: threading.Event):
        self.state = state
        self.stop_event = stop_event
        self.model = None
        self.device = None
        self._current_task: Optional[str] = None
        self._lock = threading.Lock()
    
    def _load_model(self):
        """加载模型（只执行一次）"""
        if self.model is not None:
            return
        
        self.device = Config.DEVICE
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，但配置要求使用 CUDA")
        
        print(f"💾 加载 Whisper 模型 ({Config.MODEL_NAME}) 到 {self.device} ...")
        self.model = whisper.load_model(Config.MODEL_NAME, device=self.device)
        print("✅ 模型加载完毕")
    
    def _transcribe(self, task: VideoTask) -> bool:
        """转录单个视频，返回是否成功"""
        if self.stop_event.is_set():
            return False
        
        with self._lock:
            self._current_task = task.task_id
        
        try:
            self._load_model()
            
            self.state.update(task.task_id,
                            status=TaskStatus.TRANSCRIBING,
                            started_transcribe_at=time.time())
            
            print(f"🎙️  [{task.task_id[:8]}] 开始转录: {task.title}")
            
            # 检查文件是否存在
            if not os.path.exists(task.video_path):
                raise FileNotFoundError(f"视频文件不存在: {task.video_path}")
            
            # Whisper 转录
            result = self.model.transcribe(
                task.video_path,
                fp16=(self.device == "cuda" and torch.cuda.is_available()),
                language="zh",
                verbose=False,
            )
            
            # 保存结果
            output_dir = os.path.dirname(task.video_path)
            
            # JSON
            json_path = os.path.join(output_dir, "transcript.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            # SRT
            srt_path = os.path.join(output_dir, "subtitles.srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                for i, seg in enumerate(result.get("segments", []), 1):
                    start = format_timestamp(seg["start"])
                    end = format_timestamp(seg["end"])
                    text = seg["text"].strip()
                    f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
            
            # TXT
            txt_path = os.path.join(output_dir, "transcript.txt")
            text = "\n".join(seg["text"].strip() for seg in result.get("segments", []))
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            
            self.state.update(task.task_id,
                            status=TaskStatus.COMPLETED,
                            finished_transcribe_at=time.time())
            
            print(f"✅  [{task.task_id[:8]}] 转录完成: {task.title}")
            return True
            
        except torch.cuda.OutOfMemoryError:
            print(f"❌  [{task.task_id[:8]}] GPU OOM: {task.title}")
            torch.cuda.empty_cache()
            
            # OOM 时尝试用 CPU 重试
            task_obj = self.state.get(task.task_id)
            if task_obj and task_obj.retry_count < 1:
                print(f"🔄  [{task.task_id[:8]}] 尝试使用 CPU 重试...")
                self.state.update(task.task_id,
                                status=TaskStatus.DOWNLOADED,
                                retry_count=task_obj.retry_count + 1,
                                error_msg="OOM, retrying with CPU")
                # 临时切换设备
                original_device = self.device
                try:
                    self.device = "cpu"
                    self.model = whisper.load_model(Config.MODEL_NAME, device="cpu")
                    return self._transcribe(task)
                finally:
                    self.device = original_device
                    self.model = None  # 强制重新加载GPU模型
            else:
                self.state.update(task.task_id,
                                status=TaskStatus.FAILED,
                                error_msg="GPU OOM, CPU retry also failed")
                return False
                
        except Exception as e:
            print(f"❌  [{task.task_id[:8]}] 转录失败: {e}")
            
            task_obj = self.state.get(task.task_id)
            if task_obj and task_obj.retry_count < Config.TRANSCRIBE_RETRY_LIMIT:
                self.state.update(task.task_id,
                                status=TaskStatus.DOWNLOADED,
                                retry_count=task_obj.retry_count + 1,
                                error_msg=str(e)[:200])
                time.sleep(2)
                return self._transcribe(task)  # 重试
            else:
                self.state.update(task.task_id,
                                status=TaskStatus.FAILED,
                                error_msg=str(e)[:200])
                return False
        finally:
            with self._lock:
                self._current_task = None
            # 清理GPU缓存
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def start(self, video_queue: Queue):
        """启动转录线程（单线程，GPU独占）"""
        def worker():
            while not self.stop_event.is_set():
                try:
                    task = video_queue.get(timeout=1)
                    if task is None:
                        break
                    
                    # 重新获取最新状态
                    fresh_task = self.state.get(task.task_id)
                    if not fresh_task or fresh_task.status == TaskStatus.CANCELLED:
                        continue
                    
                    self._transcribe(fresh_task)
                    
                except Empty:
                    continue
                except Exception as e:
                    print(f"❌ 转录工作器错误: {e}")
        
        self.thread = threading.Thread(target=worker, name="TranscribeWorker", daemon=True)
        self.thread.start()
    
    def stop(self):
        """优雅停止"""
        print("⏹️  停止转录工作器...")
        # 等待当前任务完成（最多30秒）
        with self._lock:
            if self._current_task:
                print(f"⏳ 等待当前转录完成: {self._current_task[:8]}...")
        
        self.thread.join(timeout=30)
        
        # 释放模型
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============ 流水线主控 ============

class VideoPipeline:
    """视频流水线主控"""
    
    def __init__(self):
        self.state = StateManager()
        self.stop_event = threading.Event()
        
        # 队列
        self.url_queue: Queue = Queue()
        self.video_queue: Queue = Queue(maxsize=Config.VIDEO_QUEUE_MAXSIZE)
        
        # 工作器
        self.download_worker: Optional[DownloadWorker] = None
        self.transcribe_worker: Optional[TranscribeWorker] = None
        
        # 监控
        self.monitor_thread: Optional[threading.Thread] = None
        self.start_time: Optional[float] = None
        
        # 注册退出处理
        atexit.register(self._cleanup)
    
    def _setup_signals(self):
        """设置信号处理（只在主线程调用）"""
        def handler(signum, frame):
            sig_name = signal.Signals(signum).name
            print(f"\n\n⚠️  收到信号 {sig_name}，准备优雅停止...")
            self.stop_event.set()
        
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)
        # 忽略 SIGPIPE（防止管道断开导致崩溃）
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    
    def _cleanup(self):
        """退出清理"""
        if Config.CLEANUP_ON_EXIT:
            cleanup_temp_files(Config.OUTPUT_BASE_DIR)
        self.state.save(force=True)
    
    def add_urls(self, urls: List[str]):
        """添加URL任务"""
        for url in urls:
            if not url.strip():
                continue
            task_id = str(uuid.uuid4())[:12]  # 使用UUID避免冲突
            task = VideoTask(task_id=task_id, url=url.strip())
            self.state.add(task)
            self.url_queue.put(task)
            print(f"📋 添加任务 [{task_id}]: {url[:50]}...")
    
    def start(self):
        """启动流水线"""
        self._setup_signals()
        
        print("=" * 60)
        print("🚀 视频下载-转录流水线")
        print("=" * 60)
        print(f"   并发下载: {Config.MAX_CONCURRENT_DOWNLOADS}")
        print(f"   视频队列: {Config.VIDEO_QUEUE_MAXSIZE}")
        print(f"   GPU设备: {Config.DEVICE}")
        print(f"   输出目录: {os.path.abspath(Config.OUTPUT_BASE_DIR)}")
        print("=" * 60)
        
        self.start_time = time.time()
        
        # 恢复未完成任务
        pending = self.state.get_pending()
        restored = 0
        for task in pending:
            if task.status == TaskStatus.PENDING:
                self.url_queue.put(task)
                restored += 1
            elif task.status == TaskStatus.DOWNLOADED:
                self.video_queue.put(task)
                restored += 1
        
        if restored > 0:
            print(f"🔄 恢复 {restored} 个未完成任务")
        
        # 创建工作器
        self.download_worker = DownloadWorker(
            self.state, self.video_queue, self.stop_event
        )
        self.transcribe_worker = TranscribeWorker(
            self.state, self.stop_event
        )
        
        # 启动
        self.download_worker.start(self.url_queue)
        self.transcribe_worker.start(self.video_queue)
        
        # 启动监控
        self.monitor_thread = threading.Thread(target=self._monitor, daemon=True)
        self.monitor_thread.start()
        
        # 等待完成
        try:
            self._wait_complete()
        finally:
            self.shutdown()
    
    def _monitor(self):
        """监控线程"""
        last_save = time.time()
        
        while not self.stop_event.is_set():
            time.sleep(2)
            
            # 定期保存状态
            if time.time() - last_save > Config.CHECKPOINT_INTERVAL:
                self.state.save()
                last_save = time.time()
            
            # 打印进度
            stats = self.state.stats()
            total = sum(stats.values())
            if total == 0:
                continue
            
            done = stats[TaskStatus.COMPLETED] + stats[TaskStatus.FAILED] + stats[TaskStatus.CANCELLED]
            downloading = stats[TaskStatus.DOWNLOADING]
            transcribing = stats[TaskStatus.TRANSCRIBING]
            
            print(f"\n📊 [{time.strftime('%H:%M:%S')}] "
                  f"进度: {done}/{total} | "
                  f"下载中: {downloading} | "
                  f"转录中: {transcribing} | "
                  f"队列: DL={self.url_queue.qsize()}/GPU={self.video_queue.qsize()}")
    
    def _wait_complete(self):
        """等待所有任务完成"""
        while not self.stop_event.is_set():
            # 检查是否全部完成
            if self.state.all_completed():
                print("\n✅ 所有任务处理完成！")
                break
            
            # 检查队列是否空闲（但还有进行中的任务）
            if (self.url_queue.empty() and self.video_queue.empty() and
                not self._has_active_tasks()):
                # 再检查一次，防止竞态
                time.sleep(1)
                if (self.url_queue.empty() and self.video_queue.empty() and
                    not self._has_active_tasks()):
                    print("\n✅ 所有任务处理完成！")
                    break
            
            time.sleep(0.5)
        
        if self.stop_event.is_set():
            print("\n⏳ 优雅停止中，等待当前任务完成...")
            self._drain_queues()
    
    def _has_active_tasks(self) -> bool:
        """检查是否有活动任务"""
        stats = self.state.stats()
        return stats[TaskStatus.DOWNLOADING] + stats[TaskStatus.TRANSCRIBING] > 0
    
    def _drain_queues(self):
        """排空队列（优雅停止）"""
        # 标记所有未处理任务为取消
        cancelled = 0
        while not self.url_queue.empty():
            try:
                task = self.url_queue.get_nowait()
                if task and task is not None:
                    self.state.update(task.task_id, status=TaskStatus.CANCELLED)
                    cancelled += 1
            except Empty:
                break
        
        if cancelled > 0:
            print(f"⏹️  取消 {cancelled} 个待下载任务")
        
        # 等待视频队列处理完
        print("⏳ 等待GPU转录完成当前任务...")
        timeout = 60  # 最多等60秒
        start = time.time()
        while not self.video_queue.empty() or self._has_active_tasks():
            if time.time() - start > timeout:
                print("⚠️  等待超时，强制退出")
                break
            time.sleep(0.5)
    
    def shutdown(self):
        """关闭流水线"""
        print("\n🛑 关闭流水线...")
        
        if self.download_worker:
            self.download_worker.stop()
        if self.transcribe_worker:
            self.transcribe_worker.stop()
        
        # 发送终止信号
        try:
            self.url_queue.put(None, block=False)
        except Exception:
            pass
        try:
            self.video_queue.put(None, block=False)
        except Exception:
            pass
        
        # 保存状态
        self.state.save(force=True)
        
        # 打印统计
        self._print_stats()
    
    def _print_stats(self):
        """打印最终统计"""
        stats = self.state.stats()
        total_time = time.time() - self.start_time if self.start_time else 0
        
        print("\n" + "=" * 60)
        print("📈 处理统计")
        print("=" * 60)
        for status, count in stats.items():
            if count > 0:
                print(f"   {status.value:15s}: {count:3d}")
        print("-" * 60)
        print(f"   总耗时: {total_time/60:.1f} 分钟")
        
        # 计算平均时间
        completed = [self.state.get(tid) for tid, t in self.state._tasks.items() 
                     if t.status == TaskStatus.COMPLETED]
        if completed:
            dl_times = [t.finished_download_at - t.started_download_at 
                       for t in completed if t.started_download_at and t.finished_download_at]
            tr_times = [t.finished_transcribe_at - t.started_transcribe_at 
                       for t in completed if t.started_transcribe_at and t.finished_transcribe_at]
            
            if dl_times:
                print(f"   平均下载: {sum(dl_times)/len(dl_times):.1f}s")
            if tr_times:
                print(f"   平均转录: {sum(tr_times)/len(tr_times):.1f}s")
        
        print("=" * 60)


def main():
    """主入口"""
    pipeline = VideoPipeline()
    
    # 命令行参数或交互式输入
    import sys
    
    if len(sys.argv) > 1:
        # 从文件读取URL
        url_file = sys.argv[1]
        if os.path.exists(url_file):
            with open(url_file, 'r') as f:
                urls = [line.strip() for line in f if line.strip()]
            pipeline.add_urls(urls)
        else:
            # 直接作为URL
            pipeline.add_urls(sys.argv[1:])
    else:
        # 交互式输入
        print("请输入 Bilibili 视频链接（每行一个，空行结束）:")
        urls = []
        try:
            while True:
                line = input().strip()
                if not line:
                    break
                urls.append(line)
        except EOFError:
            pass
        
        if urls:
            pipeline.add_urls(urls)
        else:
            # 尝试恢复之前的任务
            print("没有新URL，尝试恢复未完成任务...")
    
    pipeline.start()


if __name__ == "__main__":
    main()
