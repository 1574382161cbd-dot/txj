@echo off

REM 检查Python是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 请先安装Python 3.8或更高版本
    pause
    exit /b 1
)

REM 创建虚拟环境
if not exist "venv" (
    echo 创建虚拟环境...
    python -m venv venv
)

REM 激活虚拟环境
call venv\Scripts\activate

REM 安装依赖
 echo 安装依赖...
pip install -r requirements.txt

REM 运行项目
echo 运行项目...
python -m truck_cls.gui_app

REM 暂停以查看输出
pause
