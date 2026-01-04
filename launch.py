#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
火灾检测项目快速启动脚本
快速启动Streamlit Web界面
"""

import os
import sys
import subprocess
import platform
import webbrowser
import time
from pathlib import Path

def check_dependencies():
    """检查依赖项是否安装"""
    required_packages = ['streamlit', 'torch', 'numpy', 'pandas', 'matplotlib', 'seaborn', 'scipy', 'sklearn']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ 缺少依赖包: {', '.join(missing_packages)}")
        print(f"请运行: pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ 所有依赖包已安装")
    return True

def check_data_directory():
    """检查数据目录是否存在"""
    data_dirs = [
        "Indoor Laboratory Fire Dataset",
        "data/raw/Indoor Laboratory Fire Dataset",
        os.getenv("DATA_DIR")
    ]
    
    for data_dir in data_dirs:
        if data_dir and os.path.exists(data_dir):
            print(f"✅ 找到数据目录: {data_dir}")
            return True
    
    print("⚠️  未找到数据目录，请确保以下任一目录存在：")
    print("   - Indoor Laboratory Fire Dataset/")
    print("   - data/raw/Indoor Laboratory Fire Dataset/")
    print("   - 或设置环境变量 DATA_DIR")
    return False

def create_outputs_dir():
    """创建输出目录"""
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    print("✅ 输出目录已准备就绪")

def launch_streamlit():
    """启动Streamlit应用"""
    app_path = "scripts/app.py"
    
    if not os.path.exists(app_path):
        print(f"❌ 找不到应用文件: {app_path}")
        return False
    
    print("🚀 启动Streamlit应用...")
    print("=" * 60)
    print("🌐 Web界面将在浏览器中自动打开")
    print("📍 本地地址: http://localhost:8501")
    print("⏹️  按 Ctrl+C 停止服务")
    print("=" * 60)
    
    # 启动streamlit
    try:
        # 延迟几秒后自动打开浏览器
        def open_browser():
            time.sleep(3)
            webbrowser.open('http://localhost:8501')
        
        import threading
        timer = threading.Timer(3.0, open_browser)
        timer.start()
        
        # 启动streamlit服务
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", app_path,
            "--server.headless", "false",
            "--server.runOnSave", "true",
            "--theme.primaryColor", "#FF6B6B",
            "--theme.backgroundColor", "#FFFFFF",
            "--theme.secondaryBackgroundColor", "#F0F2F6"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 应用已停止")
        return True
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        return False

def main():
    """主函数"""
    print("🔥 火灾检测项目启动器")
    print("=" * 60)
    
    # 环境检查
    print("🔍 检查运行环境...")
    
    if not check_dependencies():
        return 1
    
    check_data_directory()  # 警告但不阻止启动
    create_outputs_dir()
    
    print("\n✅ 环境检查完成")
    print("🚀 准备启动Web界面...")
    
    # 启动应用
    success = launch_streamlit()
    
    return 0 if success else 1

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n👋 用户取消启动")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 启动过程中发生错误: {e}")
        sys.exit(1)
