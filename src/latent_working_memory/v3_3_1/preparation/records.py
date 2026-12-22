"""按输入顺序分批和预取本地语料。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice


def batches(items, size):
    items = iter(items)
    while batch := list(islice(items, size)):
        yield batch


def prefetch(items, prepare, size):
    """按输入顺序返回 CPU 预处理结果，最多预取 size 条。"""
    items = iter(items)
    try:
        first = next(items)
    except StopIteration:
        return
    # Fast tokenizer 首次编码可能重置 padding 和 truncation 设置。
    first = prepare(first)
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = deque(executor.submit(prepare, item) for item in islice(items, size))
        yield first
        del first
        for item in items:
            result = pending.popleft().result()
            pending.append(executor.submit(prepare, item))
            yield result
        while pending:
            yield pending.popleft().result()
