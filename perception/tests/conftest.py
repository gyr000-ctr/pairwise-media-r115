import os
import sys

# 保证无论从哪个工作目录、以何种路径调用 pytest，都能导入上一级的
# perception 包（perception/perception/）。与 ../conftest.py 的作用一致，
# 但本文件与测试模块同目录，会在测试模块导入前最先执行。
_TASK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TASK_DIR not in sys.path:
    sys.path.insert(0, _TASK_DIR)
