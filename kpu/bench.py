"""Run on the host after forwarding port 18080 to the board's localhost:8080."""

import json
import urllib.request
from time import monotonic


def post(path, **payload):
    request = urllib.request.Request(
        "http://127.0.0.1:18080/" + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def run(prompts, count):
    steps = milliseconds = 0
    for prompt in prompts:
        start = monotonic()
        result = post(
            "completion",
            prompt=prompt,
            n_predict=count,
            temperature=0,
            seed=42,
            cache_prompt=False,
            ignore_eos=True,
        )
        t = result["timings"]
        if t["cache_n"] or t["predicted_n"] != count:
            raise RuntimeError(t)
        print(
            json.dumps(
                {
                    "prompt": prompt,
                    "wall": monotonic() - start,
                    "content": result["content"],
                    "timings": t,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        steps += count - 1
        milliseconds += t["predicted_ms"]
    print(
        f"{count} tokens/request: {1000 * steps / milliseconds:.3f} decode tok/s",
        flush=True,
    )


if __name__ == "__main__":
    city = "请用中文简单介绍一下杭州。"
    tokens = post(
        "tokenize",
        content="请分析在边缘设备上运行语言模型时，内存带宽和计算量如何影响速度。" * 5,
    )["tokens"][:64]
    run(["中国的首都是哪里？", city, "用一句话解释什么是人工智能。", tokens], 24)
    run([city, tokens], 64)
