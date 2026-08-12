"""隐私哈希 —— 对外暴露的标识符不该是数据集的原始行号。

原版思路（`_hash_and_mod`）：对敏感字段做 SHA256 哈希，得到确定性、
不可逆的短标识符。但 LEDGAR 本身没有 author_id 这类真实敏感字段——
真正该哈希的是我们自己造出来的 chunk doc_id：内部索引里它就是 LEDGAR
的原始行号，直接通过 API 原样返回，等于把数据集的内部结构（行数、顺序）
泄露给调用方。所以哈希只发生在"跨越 API 边界"这一步，内部索引仍用原始
doc_id 方便调试和定位，对外响应一律换成哈希值。
"""

from __future__ import annotations

import hashlib
import os

# 生产环境应该从密钥管理服务读取，不要硬编码。这里给个默认值
# 只是为了本地开发不用额外配置就能跑起来。
DEFAULT_SALT = os.environ.get("PRIVACY_HASH_SALT", "compliance-analyzer-dev-salt")


def hash_id(value: str, salt: str = DEFAULT_SALT) -> str:
    """确定性哈希：同样的 value+salt 永远得到同样的输出，但不可逆推回 value。

    截断到 16 个十六进制字符（64 bit）——"外部标识符不重复、不可逆"这个
    需求用不上完整的 256 bit，截断换来更短的 ID，不影响碰撞概率。
    """
    digest = hashlib.sha256(f"{value}{salt}".encode()).hexdigest()
    return digest[:16]
