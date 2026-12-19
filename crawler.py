"""成都二手房挂牌数据采集脚本（课程作业用途）

合规约定：
1. 运行前先读取 robots.txt，不允许则直接停止，不绕过。
2. 只采集公开列表页字段，不登录、不绕过验证码、不采集个人信息。
3. 每次请求间隔不少于 --delay 秒，并附加随机抖动。
4. 数据仅用于课程作业分析，不对外分发原始数据集。

用法：
    python crawler.py --pages 3 --out data/listings.csv
    python crawler.py --demo --out data/listings.csv   # 生成结构示例数据，用于跑通流程
"""

import argparse
import csv
import os
import random
import re
import time
from datetime import datetime
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

BASE = "https://cd.lianjia.com"
LIST_PATH = "/ershoufang/pg{page}/"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36 "
    "CourseResearchBot/1.0 (educational use; contact: student@example.edu)"
)

FIELDS = [
    "小区", "行政区域", "建筑面积(㎡)", "楼层", "房龄(年)",
    "装修", "挂牌单价(元/㎡)", "挂牌总价(万)",
]


def robots_allowed(path):
    """读取并解析 robots.txt；无法确认时默认拒绝。"""
    rp = RobotFileParser()
    try:
        resp = requests.get(urljoin(BASE, "/robots.txt"), headers={"User-Agent": UA}, timeout=10)
        resp.raise_for_status()
        rp.parse(resp.text.splitlines())
    except Exception as exc:
        print(f"[warn] 无法读取 robots.txt: {exc} -> 出于合规考虑默认拒绝")
        return False
    allowed = rp.can_fetch(UA, urljoin(BASE, path))
    if not allowed:
        print("[blocked] robots.txt 不允许抓取该路径，按合规要求停止。")
        print("        替代方案：贝壳 APP「查成交」手动采集，或成都住建蓉e办官方数据。")
    return allowed


def _text(selector, root, default=""):
    node = root.select_one(selector)
    return node.get_text(strip=True) if node else default


def parse_house(li):
    """把一条列表项解析成项目所需字段；解析失败返回 None。"""
    try:
        title = _text(".title a", li)
        community = title.split()[0] if title else "未知小区"

        info = _text(".houseInfo", li)
        area_match = re.search(r"([\d.]+)\s*平米", info)
        if not area_match:
            return None
        area = float(area_match.group(1))

        decoration = next((p for p in info.split("|") if p.strip() in ("毛坯", "简装", "精装")), "简装")
        floor_raw = next((p for p in info.split("|") if "楼层" in p), "")
        if "低楼层" in floor_raw:
            floor = "低楼层"
        elif "高楼层" in floor_raw:
            floor = "高楼层"
        else:
            floor = "中楼层"

        year_match = re.search(r"(\d{4})年建", info)
        age = max(0, datetime.now().year - int(year_match.group(1))) if year_match else 10

        area_name = _text(".positionInfo .areaName", li)
        district = area_name.split()[0] if area_name else "高新区"

        total_match = re.search(r"([\d.]+)", _text(".totalPrice span", li))
        if not total_match:
            return None
        total = float(total_match.group(1))

        unit_match = re.search(r"([\d,]+)", _text(".unitPrice span", li))
        unit = int(unit_match.group(1).replace(",", "")) if unit_match else round(total * 10000 / area)

        return {
            "小区": community,
            "行政区域": district,
            "建筑面积(㎡)": area,
            "楼层": floor,
            "房龄(年)": age,
            "装修": decoration,
            "挂牌单价(元/㎡)": unit,
            "挂牌总价(万)": total,
        }
    except Exception:
        return None


def write_csv(rows, out):
    parent = os.path.dirname(os.path.abspath(out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def crawl(pages, out, delay):
    if not robots_allowed(LIST_PATH.format(page=1)):
        return 1

    rows = []
    session = requests.Session()
    session.headers.update({"User-Agent": UA})

    for page in range(1, pages + 1):
        url = urljoin(BASE, LIST_PATH.format(page=page))
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                print(f"[stop] 第 {page} 页返回 {resp.status_code}，可能被反爬拦截。")
                break
            head = resp.text[:2000].lower()
            if "验证" in head or "captcha" in head:
                print("[stop] 检测到验证码，停止采集（不绕过）。")
                break

            soup = BeautifulSoup(resp.text, "lxml")
            items = soup.select(".sellListContent > li")
            if not items:
                print(f"[info] 第 {page} 页无房源，结束。")
                break

            parsed = [row for li in items if (row := parse_house(li)) is not None]
            rows.extend(parsed)
            print(f"[ok] 第 {page} 页解析 {len(parsed)} 条，累计 {len(rows)} 条")
        except Exception as exc:
            print(f"[stop] 第 {page} 页请求失败: {exc}")
            break

        time.sleep(delay + random.uniform(0, 1))

    if not rows:
        print("[warn] 未采集到数据，未写入文件。请改用手动采集或官方数据。")
        return 1

    write_csv(rows, out)
    print(f"[done] 已保存 {len(rows)} 条到 {out}")
    return 0


def make_demo(out, n=200):
    """生成结构与真实采集一致的示例数据，仅用于本地跑通流程。"""
    random.seed(42)
    districts = ["锦江区", "青羊区", "武侯区", "成华区", "金牛区", "高新区", "天府新区", "郫都区"]
    base = {
        "锦江区": 25000, "青羊区": 20000, "武侯区": 18000, "成华区": 17000,
        "金牛区": 16500, "高新区": 23000, "天府新区": 19000, "郫都区": 12000,
    }
    rows = []
    for _ in range(n):
        district = random.choice(districts)
        area = random.randint(50, 200)
        age = random.randint(0, 25)
        unit = int(base[district] * (1 - age * 0.01) * random.uniform(0.9, 1.1))
        rows.append({
            "小区": f"小区_{random.randint(1, 999)}",
            "行政区域": district,
            "建筑面积(㎡)": area,
            "楼层": random.choice(["低楼层", "中楼层", "高楼层"]),
            "房龄(年)": age,
            "装修": random.choices(["毛坯", "简装", "精装"], weights=[0.2, 0.5, 0.3])[0],
            "挂牌单价(元/㎡)": unit,
            "挂牌总价(万)": round(unit * area / 10000, 1),
        })
    write_csv(rows, out)
    print(f"[demo] 已生成 {len(rows)} 条示例数据到 {out}（非真实成交数据）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="成都二手房挂牌数据合规采集")
    parser.add_argument("--pages", type=int, default=3, help="采集页数，默认 3")
    parser.add_argument("--out", default="data/listings.csv", help="输出 CSV 路径")
    parser.add_argument("--delay", type=float, default=3.0, help="每页请求最小间隔秒数")
    parser.add_argument("--demo", action="store_true", help="生成示例数据而非真实采集")
    args = parser.parse_args()

    if args.demo:
        make_demo(args.out)
    else:
        raise SystemExit(crawl(args.pages, args.out, args.delay))
