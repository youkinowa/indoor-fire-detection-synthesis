#!/bin/bash

echo "===================================="
echo "   火灾检测项目 Web 界面启动器"
echo "===================================="
echo

# 检查Python是否可用
if ! command -v python &> /dev/null; then
    echo "[错误] Python未安装或未添加到PATH"
    echo "请安装Python3"
    exit 1
fi

echo "[检查] Python版本: $(python --version)"

# 检查是否安装了streamlit
if ! python -c "import streamlit" &> /dev/null; then
    echo "[错误] Streamlit未安装"
    echo "[安装] 正在尝试安装..."
    pip install streamlit
    if [ $? -ne 0 ]; then
        echo "安装失败，请手动运行: pip install streamlit"
        exit 1
    fi
fi

# 检查数据目录
echo "[检查] 数据目录..."
if [ -d "Indoor Laboratory Fire Dataset" ]; then
    echo "[成功] 找到数据目录: Indoor Laboratory Fire Dataset"
elif [ -d "data/raw/Indoor Laboratory Fire Dataset" ]; then
    echo "[成功] 找到数据目录: data/raw/Indoor Laboratory Fire Dataset"
else
    echo "[警告] 未找到数据目录，请确保以下目录之一存在:"
    echo "  - Indoor Laboratory Fire Dataset/"
    echo "  - data/raw/Indoor Laboratory Fire Dataset/"
    echo
    echo "按Enter键继续启动..."
    read
fi

# 创建输出目录
mkdir -p outputs

echo
echo "[启动] 正在启动Streamlit Web界面..."
echo "[地址] http://localhost:8501"
echo "[提示] 按 Ctrl+C 停止服务"
echo

# 启动streamlit
streamlit run scripts/app.py

# 如果出错，暂停以便查看错误信息
if [ $? -ne 0 ]; then
    echo
    echo "[错误] 启动失败"
    read -p "按Enter键退出..."
fi
