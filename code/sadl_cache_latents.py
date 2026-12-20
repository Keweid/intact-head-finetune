"""用 SADL 版 INTACT 的冻结编码器缓存数据集每一帧的潜变量。做法与 cache_latents.py 完全相同（同一份代码），只是模型类换成 SADL 的。

用法: python sadl_cache_latents.py <检查点目录名> [数据集名] [块大小]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import cache_latents as cl  # noqa: E402

sys.path.remove(str(cl.REPO))
sys.path.insert(0, str(cl.DATA / 'downloads' / 'sadl-code' / 'src' / 'model'))

if __name__ == '__main__':
    cl.main()
    if 'sadl-code' not in sys.modules['jepa'].__file__:
        raise SystemExit('载入的不是 SADL 的模型代码')
