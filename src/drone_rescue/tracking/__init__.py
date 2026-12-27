"""跟踪层（Task 1-3 已在原仓库完成，此处为重写工作区的骨架）。

依赖方向约束：geometry →（无）；association → geometry；tracker → association, geometry；
tracklets 是适配器。禁止反向 import（原仓库 Task 3 断循环教训，tests/test_geometry.py 有静态守卫）。
"""
