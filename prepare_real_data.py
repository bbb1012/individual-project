"""把公开的成都链家真实成交记录清洗成项目所需的 listings.csv。

数据来源：GitHub Dectinc/Lianjia_House_Info（2017 年成都链家真实成交记录）
- 成都成交记录_20170503.xlsx：123826 条逐套成交，含挂牌价/成交价/面积/楼层/装修
- cd_info.csv：9465 个小区信息，含行政区域与建筑年代，用于补全区域和房龄
"""

import pandas as pd

BASE = "C:/Users/25529/WorkBuddy/2026-12-19-23-55-40"

DISTRICT_MAP = {
    "锦江": "锦江区", "青羊": "青羊区", "武侯": "武侯区", "成华": "成华区",
    "金牛": "金牛区", "高新": "高新区", "天府新区": "天府新区", "郫都": "郫都区",
    "龙泉驿": "龙泉驿区", "新都": "新都区", "温江": "温江区", "双流": "双流区",
    "青白江": "青白江区", "都江堰": "都江堰市", "彭州": "彭州市", "崇州": "崇州市",
    "邛崃": "邛崃市", "大邑": "大邑县", "金堂": "金堂县", "蒲江": "蒲江县", "新津": "新津区",
}


def norm_floor(value):
    text = str(value)
    if "低楼层" in text:
        return "低楼层"
    if "高楼层" in text:
        return "高楼层"
    return "中楼层"


def norm_deco(value):
    text = str(value).strip()
    for key in ("毛坯", "简装", "精装"):
        if key in text:
            return key
    return "其他"


def main():
    deal = pd.read_excel(f"{BASE}/data/raw/成都成交记录_20170503.xlsx")
    info = pd.read_csv(f"{BASE}/data/raw/cd_info.csv")

    info = info[["ID", "区域", "建筑年代"]].rename(columns={"ID": "小区ID"})
    info["建筑年代"] = pd.to_numeric(
        info["建筑年代"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )

    df = deal.merge(info, on="小区ID", how="left")
    for col in ["挂牌价", "成交价", "单价", "建筑面积"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["行政区域"] = df["区域"].map(DISTRICT_MAP).fillna(df["区域"]).fillna("未知区域")

    deal_year = pd.to_numeric(
        df["成交日期"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )
    df["房龄(年)"] = (deal_year - df["建筑年代"]).clip(lower=0).fillna(10).astype(int)

    df["楼层"] = df["楼层"].apply(norm_floor)
    df["装修"] = df["装修"].apply(norm_deco)

    df["挂牌总价(万)"] = df["挂牌价"]
    df["成交总价(万)"] = df["成交价"]
    df["挂牌单价(元/㎡)"] = (
        df["挂牌价"] * 10000 / df["建筑面积"].replace(0, pd.NA)
    ).round().fillna(0).astype(int)
    df["成交单价(元/㎡)"] = pd.to_numeric(df["单价"], errors="coerce").fillna(0).astype(int)
    df["折价率(%)"] = (
        df["成交价"] / df["挂牌价"].replace(0, pd.NA) * 100
    ).round(2).fillna(0)

    out = df[[
        "小区名称", "行政区域", "建筑面积", "楼层", "房龄(年)", "装修",
        "挂牌单价(元/㎡)", "挂牌总价(万)", "成交总价(万)", "成交单价(元/㎡)", "折价率(%)",
    ]].rename(columns={"小区名称": "小区", "建筑面积": "建筑面积(㎡)"})

    out = out.dropna(subset=["挂牌总价(万)", "成交总价(万)", "建筑面积(㎡)"])
    out = out[out["挂牌总价(万)"] > 0]

    target = f"{BASE}/data/listings.csv"
    out.to_csv(target, index=False, encoding="utf-8-sig")
    print("SAVED:", len(out), "rows ->", target)
    print("DISTRICTS:", sorted(out["行政区域"].unique().tolist()))
    print("SAMPLE:")
    print(out.head(5).to_string())


if __name__ == "__main__":
    main()
