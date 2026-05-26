"""
终端输出重定向和保存工具
用于将所有终端输出同时显示在终端和保存到文件中
"""

import sys
import os
import threading
from datetime import datetime
from typing import Optional, TextIO


class TeeOutput:
    """
    输出重定向类，同时写入终端和文件
    支持线程安全的文件写入
    """
    
    def __init__(self, file_path: str, original_stream: TextIO):
        """
        初始化输出重定向
        
        Args:
            file_path: 日志文件路径
            original_stream: 原始输出流 (通常是sys.stdout)
        """
        print(f"DEBUG: [OUTPUT_LOGGER] 初始化输出重定向到文件: {file_path}")
        
        self.file_path = file_path
        self.original_stream = original_stream
        # 🎯 修复: 保存真实的终端流，确保颜色输出正常
        self.real_terminal = sys.__stdout__  # 真正的终端输出流
        self.file_stream = None
        self.lock = threading.Lock()
        
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        # 打开文件用于写入
        try:
            self.file_stream = open(file_path, 'w', encoding='utf-8', buffering=1)  # 行缓冲
            print(f"DEBUG: [OUTPUT_LOGGER] 成功打开日志文件: {file_path}")
            
            # 写入文件头信息
            header = f"=== MASBench 终端输出日志 ===\n"
            header += f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            header += f"日志文件: {file_path}\n"
            header += "=" * 50 + "\n\n"
            self.file_stream.write(header)
            self.file_stream.flush()
            
        except Exception as e:
            print(f"ERROR: [OUTPUT_LOGGER] 无法打开日志文件 {file_path}: {e}")
            self.file_stream = None
    
    def _remove_ansi_codes(self, text: str) -> str:
        """
        移除ANSI转义序列（颜色代码）
        
        Args:
            text: 包含ANSI代码的文本
            
        Returns:
            移除ANSI代码后的纯文本
        """
        import re
        # 🎯 修复: 更全面的ANSI转义序列移除模式
        # 匹配所有类型的ANSI序列：颜色、光标控制、样式等
        ansi_patterns = [
            r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])',  # 标准ANSI序列
            r'\x1B\[[0-9;]*[mGKHf]',                     # 常见颜色和光标序列
            r'\x1B\[[0-9;]*[ABCDEFGJKSTf]',             # 光标移动序列
            r'\x1B\].*?\x07',                            # OSC序列 (以BEL结尾)
            r'\x1B\].*?\x1B\\',                          # OSC序列 (以ST结尾)
        ]
        
        clean_text = text
        for pattern in ansi_patterns:
            ansi_escape = re.compile(pattern)
            clean_text = ansi_escape.sub('', clean_text)
        
        return clean_text
    
    def write(self, text: str) -> None:
        """
        写入文本到终端和文件
        
        Args:
            text: 要写入的文本
        """
        with self.lock:
            # 🎯 修复: 优先写入真实终端，确保颜色正常显示
            if self.real_terminal:
                try:
                    self.real_terminal.write(text)
                    self.real_terminal.flush()
                except Exception as e:
                    # 如果真实终端写入失败，回退到原始流
                    if self.original_stream:
                        try:
                            self.original_stream.write(text)
                            self.original_stream.flush()
                        except Exception:
                            pass
            
            # 写入文件（移除ANSI颜色代码）
            if self.file_stream:
                try:
                    clean_text = self._remove_ansi_codes(text)
                    self.file_stream.write(clean_text)
                    self.file_stream.flush()  # 确保立即写入文件
                except Exception as e:
                    # 文件写入失败时输出到真实终端
                    if self.real_terminal:
                        self.real_terminal.write(f"ERROR: [OUTPUT_LOGGER] 文件写入失败: {e}\n")
    
    def flush(self) -> None:
        """刷新所有输出流"""
        with self.lock:
            # 🎯 修复: 优先刷新真实终端
            if self.real_terminal:
                try:
                    self.real_terminal.flush()
                except Exception:
                    pass
            
            if self.original_stream:
                try:
                    self.original_stream.flush()
                except Exception:
                    pass
            
            if self.file_stream:
                try:
                    self.file_stream.flush()
                except Exception:
                    pass
    
    def close(self) -> None:
        """关闭文件流"""
        print(f"DEBUG: [OUTPUT_LOGGER] 关闭输出重定向")
        
        with self.lock:
            if self.file_stream:
                try:
                    # 写入文件尾信息
                    footer = f"\n\n" + "=" * 50 + "\n"
                    footer += f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    footer += "=== MASBench 终端输出日志结束 ===\n"
                    self.file_stream.write(footer)
                    self.file_stream.flush()
                    self.file_stream.close()
                    print(f"DEBUG: [OUTPUT_LOGGER] 日志文件已关闭: {self.file_path}")
                except Exception as e:
                    print(f"ERROR: [OUTPUT_LOGGER] 关闭日志文件失败: {e}")
                finally:
                    self.file_stream = None


class OutputManager:
    """
    输出管理器，负责管理输出重定向的生命周期
    """
    
    def __init__(self, log_dir: str = "txt_logs", experiment_name: Optional[str] = None):
        """
        初始化输出管理器
        
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称（可选）
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.tee_output = None
        self.original_stdout = None
        self.is_redirected = False
        
        print(f"DEBUG: [OUTPUT_MANAGER] 初始化输出管理器，日志目录: {log_dir}")
    
    def start_logging(self) -> str:
        """
        开始日志记录（重定向stdout）
        
        Returns:
            日志文件路径
        """
        if self.is_redirected:
            print(f"WARNING: [OUTPUT_MANAGER] 输出重定向已经启动")
            return None
        
        # 生成日志文件路径
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.experiment_name:
            filename = f"terminal_output_{self.experiment_name}_{timestamp}.txt"
        else:
            filename = f"terminal_output_{timestamp}.txt"
        
        log_file_path = os.path.join(self.log_dir, filename)
        
        print(f"DEBUG: [OUTPUT_MANAGER] 开始终端输出重定向到: {log_file_path}")
        
        # 保存原始stdout
        self.original_stdout = sys.stdout
        
        # 创建TeeOutput并重定向
        self.tee_output = TeeOutput(log_file_path, self.original_stdout)
        sys.stdout = self.tee_output
        
        self.is_redirected = True
        print(f"DEBUG: [OUTPUT_MANAGER] 终端输出重定向已启动")
        
        return log_file_path
    
    def stop_logging(self) -> None:
        """
        停止日志记录（恢复stdout）
        """
        if not self.is_redirected:
            print(f"DEBUG: [OUTPUT_MANAGER] 输出重定向未启动，无需停止")
            return
        
        print(f"DEBUG: [OUTPUT_MANAGER] 停止终端输出重定向")
        
        # 恢复原始stdout
        if self.original_stdout:
            sys.stdout = self.original_stdout
        
        # 关闭TeeOutput
        if self.tee_output:
            self.tee_output.close()
            self.tee_output = None
        
        self.is_redirected = False
        print(f"DEBUG: [OUTPUT_MANAGER] 终端输出重定向已停止")
    
    def __enter__(self):
        """上下文管理器进入"""
        return self.start_logging()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.stop_logging()


# 全局输出管理器实例
_global_output_manager: Optional[OutputManager] = None


def start_global_logging(log_dir: str = "txt_logs", experiment_name: Optional[str] = None) -> str:
    """
    启动全局输出日志记录
    
    Args:
        log_dir: 日志目录
        experiment_name: 实验名称
        
    Returns:
        日志文件路径
    """
    global _global_output_manager
    
    if _global_output_manager and _global_output_manager.is_redirected:
        print(f"WARNING: 全局输出日志记录已经启动")
        return None
    
    _global_output_manager = OutputManager(log_dir, experiment_name)
    return _global_output_manager.start_logging()


def stop_global_logging() -> None:
    """停止全局输出日志记录"""
    global _global_output_manager
    
    if _global_output_manager:
        _global_output_manager.stop_logging()
        _global_output_manager = None


# 测试代码
if __name__ == "__main__":
    print("=== 测试OutputLogger ===")
    
    # 测试1: 使用上下文管理器
    print("\n--- 测试1: 上下文管理器模式 ---")
    with OutputManager("test_logs", "test_experiment") as log_file:
        print(f"日志文件: {log_file}")
        print("这是测试输出 1")
        print("这是测试输出 2")
        print("包含中文的测试输出：你好世界！")
    
    print("上下文管理器测试完成")
    
    # 测试2: 手动管理
    print("\n--- 测试2: 手动管理模式 ---")
    manager = OutputManager("test_logs", "manual_test")
    log_file = manager.start_logging()
    print(f"手动模式日志文件: {log_file}")
    print("手动模式测试输出 1")
    print("手动模式测试输出 2")
    manager.stop_logging()
    
    print("手动管理测试完成")
    
    # 测试3: 全局模式
    print("\n--- 测试3: 全局模式 ---")
    log_file = start_global_logging("test_logs", "global_test")
    print(f"全局模式日志文件: {log_file}")
    print("全局模式测试输出 1")
    print("全局模式测试输出 2")
    stop_global_logging()
    
    print("全局模式测试完成")
    print("=== OutputLogger 测试完成 ===")
