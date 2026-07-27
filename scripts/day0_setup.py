#!/usr/bin/env python3
"""
Day 0 —— 让原版 sample code 先跑起来（不改一行业务逻辑）

做四件事：
  1. 把参考代码复制到 _reference/（已加进 .gitignore，物理隔离，不进你的 src/）
  2. 把被强行改成 .py 的配置/部署文件改回正确后缀
  3. 复制数据集到 data/raw/
  4. 逐个模块试 import，把真实报错打出来

用法：
    python scripts/day0_setup.py
    python scripts/day0_setup.py --check-only     # 只做第 4 步

注意：这是唯一一个"我帮你写好"的脚本。从 Day 1 起，代码由你写。
"""

from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
REFERENCE = PROJECT / "_reference"

# 参考代码可能在的位置（不同机器路径不同，按顺序找）
CANDIDATE_SOURCES = [
    Path.home() / "Desktop" / "goldman_compliance (1)" / "goldman_compliance",
    PROJECT.parent / "goldman_compliance (1)" / "goldman_compliance",
    PROJECT / "goldman_compliance",
]

# 后缀被污染的文件：(错误后缀模式, 正确文件名)
SUFFIX_FIXES = {
    "docker/Dockerfile.py": "docker/Dockerfile",
    "docker/docker-compose.yml.py": "docker/docker-compose.yml",
    "kubernetes/deployment.yaml.py": "kubernetes/deployment.yaml",
    "kubernetes/service.yaml.py": "kubernetes/service.yaml",
    "configs/api_config.yaml.py": "configs/api_config.yaml",
    "configs/llm_config.yaml.py": "configs/llm_config.yaml",
    "configs/rag_config.yaml.py": "configs/rag_config.yaml",
    "src/compliance/compliance_config.yaml.py": "src/compliance/compliance_config.yaml",
}


def find_source() -> Path:
    for c in CANDIDATE_SOURCES:
        if (c / "src").is_dir():
            return c
    sys.exit(
        "❌ 找不到参考代码。请编辑本脚本顶部的 CANDIDATE_SOURCES，\n"
        "   填入 goldman_compliance 文件夹（里面有 src/ 的那一层）的绝对路径。"
    )


def step1_copy(src: Path) -> None:
    if REFERENCE.exists():
        print(f"·  _reference/ 已存在，跳过复制（要重来就先 rm -rf {REFERENCE}）")
        return
    print(f"1. 复制参考代码 {src}  →  _reference/")
    shutil.copytree(
        src,
        REFERENCE,
        ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", ".ipynb_checkpoints", "*.pyc"),
    )
    print("   ✅ 完成")


def step2_fix_suffixes() -> None:
    print("2. 修复被污染的文件后缀")
    fixed = 0
    for wrong, right in SUFFIX_FIXES.items():
        src, dst = REFERENCE / wrong, REFERENCE / right
        if src.exists():
            src.rename(dst)
            print(f"   {wrong}  →  {right}")
            fixed += 1
    print(f"   ✅ 改了 {fixed} 个" if fixed else "   ·  没有需要修的（可能已经跑过）")


def step3_copy_data() -> None:
    print("3. 复制数据集到 data/raw/")
    src = REFERENCE / "data" / "raw" / "regulatory_data.csv"
    dst = PROJECT / "data" / "raw" / "regulatory_data.csv"
    if not src.exists():
        print("   ⚠️  参考目录里没找到 regulatory_data.csv")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"   ✅ {dst.relative_to(PROJECT)}")


def step4_check() -> None:
    """静态检查：先看语法能不能过，再看 import 指向哪里。比直接 import 快得多。"""
    print("4. 静态检查参考代码（不装依赖也能跑）")

    py_files = sorted(
        p for p in (REFERENCE / "src").rglob("*.py")
        if "__pycache__" not in p.parts and not p.name.endswith(".yaml.py")
    )

    broken, flat_imports = [], []
    local_module_names = {p.stem for p in py_files}

    for p in py_files:
        text = p.read_text(errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            broken.append((p, e.lineno, e.msg))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root in local_module_names:
                    flat_imports.append((p, node.module, node.lineno))

    print(f"\n   扫描 {len(py_files)} 个文件")

    print("\n   ── 语法就过不了的文件 ──")
    if broken:
        for p, line, msg in broken:
            print(f"   ❌ {p.relative_to(REFERENCE)}  第 {line} 行：{msg}")
        print("      → 这类文件在分发时被截断，不可能 import 成功。")
        print("        不要花时间修补，它们本来就该由你重写。")
    else:
        print("   （无）")

    print("\n   ── 扁平 import（依赖 sys.path 才可能成功）──")
    if flat_imports:
        for p, mod, line in flat_imports:
            print(f"   ⚠️  {p.relative_to(REFERENCE)}:{line}  from {mod} import ...")
        print("      → 这正是 I-04。你的版本用 `from compliance.xxx.yyy import ...` 解决。")
    else:
        print("   （无）")

    print("\n   ── 配置文件现在能被 YAML 解析吗 ──")
    try:
        import yaml
    except ImportError:
        print("   ·  没装 pyyaml，跳过（make setup 之后再跑一次）")
        return
    for cfg in sorted((REFERENCE / "configs").glob("*.yaml")):
        try:
            data = yaml.safe_load(cfg.read_text())
            print(f"   ✅ {cfg.name}  顶层 key: {list(data)[:5] if isinstance(data, dict) else type(data).__name__}")
        except Exception as e:
            print(f"   ❌ {cfg.name}  {type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    print("=" * 70)
    print("Day 0：让原版跑起来")
    print("=" * 70)

    if not args.check_only:
        step1_copy(find_source())
        step2_fix_suffixes()
        step3_copy_data()
    elif not REFERENCE.exists():
        sys.exit("❌ _reference/ 不存在，先不加 --check-only 跑一次")

    step4_check()

    print("\n" + "=" * 70)
    print("下一步：把上面的输出粘进 notes/day00_reference.md 的『实际报错』一节，")
    print("       然后开始 Day 1 —— python scripts/eda_leakage.py")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
