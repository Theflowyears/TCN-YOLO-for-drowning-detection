"""SeaDronesSee 下载：许可前置、断点续传、按 shard 分批；不完整一律非零退出。"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.seadronessee_source import (  # noqa: E402
    API, RAW, REPO, check_license, plan_config_paths, plan_file_pairs,
)

PAGE_LIMIT = 1000  # HF tree 分页硬上限：limit 更大直接 400
_JPEG_MAGIC = b"\xff\xd8"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _stem_order_key(path: str) -> tuple[int, int, str]:
    stem = Path(path).stem
    return (0, int(stem), path) if stem.isdigit() else (1, 0, path)


def _has_numeric_label_line(head: bytes) -> bool:
    """YOLO 标签行首字段是类别号：只要有一行的首字段可解析为数字就认为内容合理。"""
    for raw in head.decode("utf-8", errors="replace").splitlines():
        fields = raw.split()
        if not fields:
            continue
        try:
            float(fields[0])
        except ValueError:
            continue
        return True
    return False


def _cached_content_is_plausible(target: Path) -> bool:
    """断点续传只信"内容像样"不信"非空"：130 字节 Git-LFS 指针与代理 200 状态返回的
    HTML 错误体都非零字节、曾被 `size > 0` 放行（本分支亲历过该失败）。图像按魔数复核、
    标签按数字字段复核；其余文件（如 data/data.yaml）非空即可，不按魔数误伤未知类型。
    """
    suffix = target.suffix.lower()
    try:
        with target.open("rb") as handle:
            head = handle.read(2048)
    except OSError:
        return False
    if not head:
        return False
    if suffix in (".jpg", ".jpeg"):
        return head.startswith(_JPEG_MAGIC)
    if suffix == ".png":
        return head.startswith(_PNG_MAGIC)
    if suffix == ".txt":
        return _has_numeric_label_line(head)
    return True


def order_pairs_numerically(
    pairs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """按整数帧号重排配对，供 `--limit` 切片前使用。

    目的是让一个 chunk 对应「帧号上最小的一段连续区间」：`plan_file_pairs` 的字典序
    （1, 10, 100, 1000, 10000…）切出来是带状带洞的帧号集合，chunk 边界没有帧号含义，
    也无法「再来一段」地扩量。

    实测限定它的价值：镜像自身的配对帧号在低位（11..1522）就是稀疏的，密集块全在
    10119..15228；把数值序的 `--limit 400` 并入既有 400 对后，16 帧满窗仍是 7 个
    （142 窗不变），因为唯一的 263 帧长 run 被跟踪器切成 135 条最长 14 帧的轨迹。
    即：排序修的是 chunk 语义，满窗稀少的根因是跟踪连续性。
    """
    return sorted(pairs, key=lambda pair: _stem_order_key(pair[0]))


def plan_rel_paths(tree, pairs) -> list[str]:
    """类表路径排最前：--limit 只切配对，不能把 data/data.yaml 切掉——
    建端的 read_swimmer_class 依赖它，缺了整批窗口都建不出来。
    """
    return plan_config_paths(tree) + [path for pair in pairs for path in pair]


def fetch(rel_paths, dest_root: Path, proxy: str | None, session: requests.Session,
          *, raw_url: str = RAW) -> dict:
    result = {"written": 0, "resumed": 0, "failed": []}
    for rel in rel_paths:
        target = dest_root / rel
        if (
            target.exists()
            and target.stat().st_size > 0
            and _cached_content_is_plausible(target)
        ):
            result["resumed"] += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            response = session.get(f"{raw_url}/{rel}", proxies={"https": proxy}, timeout=60)
            response.raise_for_status()
        except requests.RequestException as error:
            result["failed"].append([rel, f"{type(error).__name__}: {error}"])
            continue
        temp = target.with_suffix(target.suffix + ".part")
        temp.write_bytes(response.content)
        temp.replace(target)
        result["written"] += 1
    return result


def assert_download_complete(result: dict, planned: int, *, shard: str) -> None:
    """退出码闸门：任一文件失败或有路径没被记账 → 非零退出。

    下游（Task 2/3）只看退出码判完整，所以 partial 下载绝不能停在 0。
    """
    failed = result["failed"]
    unaccounted = planned - result["written"] - result["resumed"] - len(failed)
    if not failed and unaccounted == 0:
        return
    raise SystemExit(
        f"download incomplete for shard {shard!r}: planned={planned} "
        f"written={result['written']} resumed={result['resumed']} "
        f"failed={len(failed)} unaccounted={unaccounted}"
        + (f"; first failures: {failed[:3]}" if failed else "")
    )


def fetch_tree(session: requests.Session, proxy: str | None, *, api_url: str = API) -> list[dict]:
    """HF 分页上限 1000 条/页（limit 超限直接 400），下一页游标在 Link 头里。

    满页却拿不到 next 游标 = 分页被截断（Link 头缺失或格式漂移都会走到这里）；
    必须报错，不能悄悄少拉半棵树让 --limit 0 的整分片下载变成「看起来成功」。
    """
    tree: list[dict] = []
    url: str | None = f"{api_url}/tree/main?recursive=true&limit={PAGE_LIMIT}"
    page_no = 0
    while url:
        page = session.get(url, proxies={"https": proxy}, timeout=300)
        page.raise_for_status()
        entries = page.json()
        if not isinstance(entries, list):
            raise SystemExit(
                f"tree page {page_no + 1} returned {type(entries).__name__}, "
                "expected list"
            )
        tree.extend(entries)
        page_no += 1
        link = page.headers.get("Link", "")
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', link)
        if nxt is None:
            if len(entries) >= PAGE_LIMIT:
                raise SystemExit(
                    f'tree pagination truncated: page {page_no} returned the full '
                    f'{len(entries)} entries but no rel="next" cursor (Link={link!r})'
                )
            url = None
        else:
            url = nxt.group(1)
            if api_url != API:
                url = urlsplit(api_url)._replace(path=urlsplit(url).path,
                                                  query=urlsplit(url).query).geturl()
    return tree


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取 SeaDronesSee（CC0）")
    parser.add_argument("--dest", default="data/external/seadronessee")
    parser.add_argument("--shard", default="shard_000")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0, help="0 = 该 shard 全部")
    parser.add_argument("--frame-start", type=int, help="从给定的数字帧号起下载")
    parser.add_argument("--proxy", default="http://127.0.0.1:7897")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    if args.limit < 0 or (args.frame_start is not None and args.frame_start < 0):
        parser.error("limit and frame-start must be nonnegative")

    endpoint = args.endpoint.rstrip("/")
    api_url = f"{endpoint}/api/datasets/{REPO}"
    proxy = args.proxy or None
    session = requests.Session()
    response = session.get(api_url, proxies={"https": proxy}, timeout=60)
    response.raise_for_status()
    dataset = response.json()
    license_id = check_license(dataset)
    tree = fetch_tree(session, proxy, api_url=api_url)
    pairs = plan_file_pairs(tree, shard=args.shard, split=args.split)
    if not pairs:
        raise SystemExit(f"no image/label pairs under shard {args.shard!r}")
    # 切片前按帧号排序，chunk 才是「帧号上最小的一段连续区间」这种有含义的批（见
    # order_pairs_numerically）。plan_rel_paths 仍把类表路径排最前，limit 切不掉它。
    pairs = order_pairs_numerically(pairs)
    if args.frame_start is not None:
        pairs = [pair for pair in pairs if (stem := Path(pair[0]).stem).isdecimal()
                 and int(stem) >= args.frame_start]
        if not pairs:
            raise SystemExit(f"no paired images from frame {args.frame_start} in {args.shard}")
    if args.limit:
        pairs = pairs[: args.limit]
    rel = plan_rel_paths(tree, pairs)

    dest = Path(args.dest)
    started = time.time()
    result = fetch(rel, dest, proxy, session,
                   raw_url=f"{endpoint}/datasets/{REPO}/resolve/main")
    record = {
        "name": "SeaDronesSee (HF mirror dronefreak)",
        "license": license_id,
        "url": f"https://huggingface.co/datasets/{REPO}",
        "endpoint": endpoint,
        "revision_reported": dataset.get("sha"),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "allowed_use": "train-only negatives",
        "shard": args.shard,
        "frame_start": args.frame_start,
        "planned_pairs": len(pairs),
        "planned_paths": len(rel),
        "tree_entries": len(tree),
        "written": result["written"],
        "resumed": result["resumed"],
        "failed": result["failed"][:20],
        "failed_count": len(result["failed"]),
        "elapsed_s": round(time.time() - started, 1),
    }
    licenses_path = ROOT / "data" / "manifests" / "source_licenses.jsonl"
    licenses_path.parent.mkdir(parents=True, exist_ok=True)
    with licenses_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    # 先记账再判完整：partial 运行留在清单里可审计，但退出码必须非零。
    assert_download_complete(result, len(rel), shard=args.shard)
    (dest / "LICENSE.txt").write_text(
        f"{REPO} — {license_id}\n{record['url']}\nfetched {record['retrieved_at']}\n",
        encoding="utf-8",
    )
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
