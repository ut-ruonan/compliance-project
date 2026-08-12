"""隐私哈希：确定性、不可逆、不同输入不撞车。"""

from compliance.privacy.hashing import hash_id


def test_same_value_and_salt_gives_same_hash():
    assert hash_id("42", salt="s1") == hash_id("42", salt="s1")


def test_different_salt_gives_different_hash():
    assert hash_id("42", salt="s1") != hash_id("42", salt="s2")


def test_different_value_gives_different_hash():
    assert hash_id("42", salt="s1") != hash_id("43", salt="s1")


def test_output_is_16_hex_chars():
    h = hash_id("42", salt="s1")
    assert len(h) == 16
    int(h, 16)  # 不是合法十六进制会抛异常


def test_output_does_not_contain_original_value():
    h = hash_id("42", salt="s1")
    assert "42" not in h
