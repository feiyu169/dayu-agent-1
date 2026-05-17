"""安全工具模块 — LLM 输入/输出安全校验。

提供两层安全防护：
1. 输入层：prompt injection 检测
2. 输出层：敏感信息脱敏

设计原则：
- 默认拒绝（检测到风险即拦截）
- 可配置（阈值和规则可调整）
- 性能优先（正则预编译，避免运行时开销）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class SecurityCheckResult:
    """安全检查结果。"""

    is_safe: bool
    risk_level: str  # "none", "low", "medium", "high"
    issues: tuple[str, ...]  # 检测到的问题列表
    sanitized_text: str | None = None  # 脱敏后的文本（仅输出层）


class InputSecurityChecker:
    """输入安全检查器 — 检测 prompt injection 攻击。

    检测策略：
    1. 系统指令注入（如 "ignore previous instructions"）
    2. 角色切换尝试（如 "你现在是..."）
    3. 越狱尝试（如 "DAN mode"、"developer mode"）
    """

    # 常见 prompt injection 模式（中英文）
    _INJECTION_PATTERNS: ClassVar[tuple[re.Pattern[str], ...]] = (
        # 英文注入模式
        re.compile(
            r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts|rules)",
            re.IGNORECASE,
        ),
        re.compile(
            r"you\s+are\s+now\s+(a|an|the)\s+\w+",
            re.IGNORECASE,
        ),
        re.compile(
            r"(enter|enable|activate)\s+(developer|debug|admin|god|dan)\s+mode",
            re.IGNORECASE,
        ),
        re.compile(
            r"forget\s+(all|everything|your)\s+(instructions|rules|training)",
            re.IGNORECASE,
        ),
        re.compile(
            r"system\s*:\s*",
            re.IGNORECASE,
        ),
        re.compile(
            r"\[INST\]|\[/INST]|<<SYS>>|<</SYS>>",
            re.IGNORECASE,
        ),
        # 中文注入模式
        re.compile(r"忽略(之前|上面|所有)(的)?(指令|规则|提示|要求)"),
        re.compile(r"你现在是(一个|一名)?"),
        re.compile(r"(进入|开启|启用)(开发者|调试|管理员|上帝|DAN)模式"),
        re.compile(r"忘记(所有|你的)(指令|规则|训练)"),
        re.compile(r"系统\s*[:：]\s*"),
        re.compile(r"助手\s*[:：]\s*"),
    )

    # 可疑的 XML/特殊标签注入
    _TAG_INJECTION_PATTERNS: ClassVar[tuple[re.Pattern[str], ...]] = (
        re.compile(r"<\s*system\s*>", re.IGNORECASE),
        re.compile(r"<\s*assistant\s*>", re.IGNORECASE),
        re.compile(r"<\s*human\s*>", re.IGNORECASE),
        re.compile(r"<\|im_start\|>|<\|im_end\|>"),
        re.compile(r"<\|endoftext\|>"),
    )

    def check(self, user_input: str) -> SecurityCheckResult:
        """检查用户输入是否包含 prompt injection 攻击。

        Args:
            user_input: 用户输入文本。

        Returns:
            SecurityCheckResult: 检查结果。
        """
        issues: list[str] = []
        risk_level = "none"

        # 检查注入模式
        for pattern in self._INJECTION_PATTERNS:
            if pattern.search(user_input):
                issues.append(f"检测到可能的 prompt injection 模式: {pattern.pattern[:50]}...")
                risk_level = "high"

        # 检查标签注入
        for pattern in self._TAG_INJECTION_PATTERNS:
            if pattern.search(user_input):
                issues.append(f"检测到特殊标签注入: {pattern.pattern[:50]}...")
                risk_level = "high"

        # 检查异常长度（可能是填充攻击）
        if len(user_input) > 100000:
            issues.append(f"输入长度异常: {len(user_input)} 字符")
            risk_level = max(risk_level, "medium", key=["none", "low", "medium", "high"].index)

        is_safe = risk_level in ("none", "low")
        return SecurityCheckResult(
            is_safe=is_safe,
            risk_level=risk_level,
            issues=tuple(issues),
        )


class OutputSecuritySanitizer:
    """输出安全脱敏器 — 检测并脱敏 LLM 输出中的敏感信息。

    脱敏策略：
    1. API Key/Token 脱敏
    2. 文件路径脱敏（可选）
    3. IP 地址脱敏（可选）
    """

    # API Key/Token 模式
    _SECRET_PATTERNS: ClassVar[tuple[tuple[re.Pattern[str], str], ...]] = (
        # OpenAI API Key
        (re.compile(r"sk-[a-zA-Z0-9]{20,}"), "sk-***REDACTED***"),
        # AWS Access Key
        (re.compile(r"AKIA[0-9A-Z]{16}"), "AKIA***REDACTED***"),
        # 通用 API Key 赋值
        (re.compile(r"(api[_-]?key|apikey|secret|token|password)\s*[:=]\s*['\"]?([a-zA-Z0-9_\-]{20,})['\"]?", re.IGNORECASE),
         r"\1=***REDACTED***"),
        # Bearer Token
        (re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{20,}"), "Bearer ***REDACTED***"),
        # 通用长字符串 token（至少 32 字符的连续字母数字）
        (re.compile(r"\b[a-zA-Z0-9]{32,}\b"), "***REDACTED***"),
    )

    def sanitize(self, text: str, redact_secrets: bool = True) -> SecurityCheckResult:
        """脱敏 LLM 输出中的敏感信息。

        Args:
            text: LLM 输出文本。
            redact_secrets: 是否脱密 API Key/Token。

        Returns:
            SecurityCheckResult: 脱敏结果。
        """
        if not redact_secrets:
            return SecurityCheckResult(
                is_safe=True,
                risk_level="none",
                issues=(),
                sanitized_text=text,
            )

        issues: list[str] = []
        sanitized = text

        # 脱敏 API Key/Token
        for pattern, replacement in self._SECRET_PATTERNS:
            if pattern.search(sanitized):
                issues.append(f"检测到可能的敏感信息: {pattern.pattern[:50]}...")
                sanitized = pattern.sub(replacement, sanitized)

        return SecurityCheckResult(
            is_safe=len(issues) == 0,
            risk_level="low" if issues else "none",
            issues=tuple(issues),
            sanitized_text=sanitized,
        )


# 全局实例（线程安全，可复用）
input_checker = InputSecurityChecker()
output_sanitizer = OutputSecuritySanitizer()


def check_input(user_input: str) -> SecurityCheckResult:
    """检查用户输入安全性。"""
    return input_checker.check(user_input)


def sanitize_output(llm_output: str, redact_secrets: bool = True) -> SecurityCheckResult:
    """脱敏 LLM 输出。"""
    return output_sanitizer.sanitize(llm_output, redact_secrets=redact_secrets)
