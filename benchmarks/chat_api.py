"""Benchmark 共用的 Chat Completions 请求接口。"""

from functools import cache
from http.client import HTTPException
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential


@cache
def _project_credentials(suffix=""):
    """读取项目根目录的 .env，供进程内请求复用。"""
    values = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
    return values.get(f"OPENAI_API_KEY{suffix}"), values.get(f"OPENAI_BASE_URL{suffix}")


def resolve_credentials(provider=None):
    """按渠道选取一组凭据。同名环境变量优先，指定渠道时禁止回退到默认组。"""
    suffix = "" if provider is None else f"_{provider.upper()}"
    key_name, base_name = f"OPENAI_API_KEY{suffix}", f"OPENAI_BASE_URL{suffix}"
    file_key, file_base = _project_credentials(suffix)
    key = (os.environ.get(key_name, file_key) or "").strip()
    base = (os.environ.get(base_name, file_base) or "").strip()
    if not key or (provider is not None and not base):
        missing = key_name if not key else base_name
        raise ValueError(f"Set {missing} in the environment or the project root .env")
    organization = os.environ.get(f"OPENAI_ORGANIZATION{suffix}")
    return key, base or "https://api.openai.com/v1", organization


def _transient_error(error):
    if isinstance(error, HTTPError):
        return error.code in (408, 429) or 500 <= error.code < 600
    return isinstance(error, (URLError, TimeoutError, ConnectionError, HTTPException))


@retry(retry=retry_if_exception(_transient_error), wait=wait_random_exponential(min=1, max=30),
       stop=stop_after_attempt(5), reraise=True)
def chat_completion(model, messages, provider=None, **options):
    """发送一条 Chat Completions 请求，返回解码后的 JSON 响应。"""
    key, base, organization = resolve_credentials(provider)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if organization:
        headers["OpenAI-Organization"] = organization
    body = {"model": model, "messages": messages, **options}
    url = f"{base.rstrip('/')}/chat/completions"
    request = Request(url, data=json.dumps(body).encode(), headers=headers)
    with urlopen(request, timeout=90) as response:
        return json.load(response)
