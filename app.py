import os

import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

try:
    from sklearn.ensemble import RandomForestRegressor
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

st.set_page_config(page_title="成都二手房决策支持系统", layout="wide", page_icon="🏠")

# ================= 数据与配置 =================
# 兼容两种存放位置：data/listings.csv（本地）与仓库根目录 listings.csv（Streamlit Cloud）
DATA_CANDIDATES = ["data/listings_2026.csv", "listings_2026.csv", "data/listings.csv", "listings.csv"]

# 成都 5+2 核心区 + 近郊，估价基准价仅作兜底，优先使用真实挂牌中位数
DISTRICTS = ["锦江区", "青羊区", "武侯区", "成华区", "金牛区", "高新区", "天府新区", "郫都区"]
district_base_price = {
    "锦江区": 25000, "青羊区": 20000, "武侯区": 18000, "成华区": 17000,
    "金牛区": 16500, "高新区": 23000, "天府新区": 19000, "郫都区": 12000,
}

COLUMN_ALIASES = {
    "community": "小区", "district": "行政区域", "area": "建筑面积(㎡)",
    "floor": "楼层", "age": "房龄(年)", "decoration": "装修",
    "list_unit": "挂牌单价(元/㎡)", "list_total": "挂牌总价(万)",
    "deal_total": "成交总价(万)", "deal_unit": "成交单价(元/㎡)",
}


def simulated_data():
    """无数据文件时的兜底模拟数据，保证演示流程可运行。"""
    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        "小区": [f"小区_{i}" for i in range(n)],
        "行政区域": np.random.choice(DISTRICTS, n),
        "建筑面积(㎡)": np.random.randint(50, 200, n),
        "楼层": np.random.choice(["低楼层", "中楼层", "高楼层"], n),
        "房龄(年)": np.random.randint(0, 25, n),
        "装修": np.random.choice(["毛坯", "简装", "精装"], n, p=[0.2, 0.5, 0.3]),
    })
    base = df["行政区域"].map(district_base_price)
    df["挂牌单价(元/㎡)"] = (base * (1 - df["房龄(年)"] * 0.01)
                            * np.random.uniform(0.9, 1.1, n)).astype(int)
    df["挂牌总价(万)"] = (df["挂牌单价(元/㎡)"] * df["建筑面积(㎡)"] / 10000).round(1)
    discount = np.random.uniform(0.90, 0.97, n)
    df["成交总价(万)"] = (df["挂牌总价(万)"] * discount).round(1)
    df["成交单价(元/㎡)"] = (df["成交总价(万)"] * 10000 / df["建筑面积(㎡)"]).astype(int)
    df["折价率(%)"] = (df["成交总价(万)"] / df["挂牌总价(万)"] * 100).round(2)
    return df


def normalize_data(raw):
    """重命名列并校验必需字段；返回 (df, 错误信息)。"""
    df = raw.rename(columns=COLUMN_ALIASES)
    required = ["小区", "行政区域", "建筑面积(㎡)", "装修", "挂牌单价(元/㎡)", "挂牌总价(万)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None, f"数据缺少字段：{missing}"
    return df, None


@st.cache_data
def load_local_csv():
    for path in DATA_CANDIDATES:
        if os.path.exists(path):
            return pd.read_csv(path), path
    return None, None


# 捡漏榜专用：历史成交样本（含挂牌+成交配对），与主挂牌数据分开加载
DEALS_CANDIDATES = [
    "data/deals_2017_sample.csv", "deals_2017_sample.csv",
    "data/listings.csv", "listings.csv",
]


@st.cache_data
def load_deals_sample():
    for path in DEALS_CANDIDATES:
        if os.path.exists(path):
            d = pd.read_csv(path)
            if "成交总价(万)" in d.columns:
                return d, path
    return None, None


MODEL_FEATURES = ["建筑面积(㎡)", "行政区域", "房龄(年)", "装修", "楼层"]


@st.cache_data
def train_price_model(sample_df):
    """在真实成交数据上训练随机森林，返回供洞察与估价共用的模型包。"""
    if sample_df is None or sample_df.empty:
        return None
    target = "成交单价(元/㎡)" if "成交单价(元/㎡)" in sample_df.columns else "挂牌单价(元/㎡)"
    cols = MODEL_FEATURES + [target]
    missing = [c for c in cols if c not in sample_df.columns]
    if missing:
        return None

    data = sample_df[cols].dropna().copy()
    X = pd.get_dummies(data[MODEL_FEATURES], columns=["行政区域", "装修", "楼层"])
    y = pd.to_numeric(data[target], errors="coerce")
    valid = y.notna() & (y > 0)
    X, y = X[valid], y[valid]
    if len(y) < 50:
        return None

    model = RandomForestRegressor(
        n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
    )
    model.fit(X, y)
    mae = float(np.mean(np.abs(model.predict(X) - y)))

    return {
        "model": model,
        "columns": list(X.columns),
        "n": int(len(y)),
        "mae": mae,
        "target": target,
    }


def importance_from_pack(pack):
    """从模型包聚合出各原始特征的重要性（one-hot 列归回原特征）。"""
    if not pack:
        return None
    grouped = {"建筑面积": 0.0, "行政区域": 0.0, "房龄": 0.0, "装修状况": 0.0, "楼层": 0.0}
    for col, imp in zip(pack["columns"], pack["model"].feature_importances_):
        if col.startswith("行政区域_"):
            grouped["行政区域"] += imp
        elif col.startswith("装修_"):
            grouped["装修状况"] += imp
        elif col.startswith("楼层_"):
            grouped["楼层"] += imp
        elif col == "建筑面积(㎡)":
            grouped["建筑面积"] += imp
        elif col == "房龄(年)":
            grouped["房龄"] += imp
    total = sum(grouped.values())
    if total <= 0:
        return None
    return {k: v / total for k, v in grouped.items()}


def predict_price(pack, district, area, age, floor, deco):
    """用训练好的随机森林预测单套房源成交单价（元/㎡）。"""
    row = pd.DataFrame([{
        "建筑面积(㎡)": area,
        "行政区域": district,
        "房龄(年)": age,
        "装修": deco,
        "楼层": floor,
    }])
    X = pd.get_dummies(row, columns=["行政区域", "装修", "楼层"])
    X = X.reindex(columns=pack["columns"], fill_value=0)
    return float(pack["model"].predict(X)[0])


# ================= 侧边栏：数据入口与筛选 =================
st.sidebar.title("🔍 数据筛选")
uploaded = st.sidebar.file_uploader(
    "上传真实数据 CSV（可选）",
    type=["csv"],
    help="上传后本次会话立即使用，无需改仓库。字段格式与 listings.csv 一致即可（支持英文列名）。",
)

data_source = ""
if uploaded is not None:
    try:
        df, error = normalize_data(pd.read_csv(uploaded))
        if error:
            st.sidebar.error(f"{error}，已回退到模拟数据。")
            df = None
        else:
            data_source = f"页面上传的数据（{len(df)} 条）"
    except Exception as exc:
        st.sidebar.error(f"CSV 读取失败：{exc}，已回退到模拟数据。")
        df = None
else:
    local_raw, found_path = load_local_csv()
    if local_raw is not None:
        df, error = normalize_data(local_raw)
        if error:
            st.sidebar.error(f"{error}，已回退到模拟数据。")
            df = None
        else:
            data_source = f"仓库数据 {found_path}（{len(df)} 条）"
    else:
        df = None

is_real_data = df is not None
if df is None:
    df = simulated_data()

# 真实挂牌数据通常不含逐套成交价，相关指标需要降级显示
has_deal = ("成交总价(万)" in df.columns
            and df["成交总价(万)"].notna().any())

available = sorted(df["行政区域"].dropna().unique())
selected_districts = st.sidebar.multiselect("选择行政区域", available, default=available)
filtered_df = df[df["行政区域"].isin(selected_districts)]

st.sidebar.markdown("---")
if is_real_data:
    st.sidebar.success(f"数据来源：{data_source}")
else:
    st.sidebar.warning("当前使用模拟数据。请在左侧上传 CSV，或检查仓库中的 listings.csv。")
if not has_deal:
    st.sidebar.info("当前为在售挂牌快照，无逐套成交价；捡漏榜改用同区域同面积段低价逻辑。")

# ================= 主页面 =================
st.title("🏠 成都二手房价格影响因素分析与购房决策支持系统")
source_note = data_source if is_real_data else "模拟数据（演示用）"
price_basis = "逐套成交价" if has_deal else "在售挂牌价（人工导出快照）"
st.markdown(
    f"本系统当前基于 **{len(df):,} 条**成都二手房记录（{source_note}），"
    f"价格口径为 **{price_basis}**，通过特征价格思路与统计对比，"
    "提供市场洞察与单套性价比判断。"
)

# 训练一次真实价格模型，供「价格影响洞察」与「智能估价」两个标签页共用
model_pack = None
if SKLEARN_OK:
    model_sample = filtered_df.sample(n=min(8000, len(filtered_df)), random_state=42)
    model_pack = train_price_model(model_sample)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 市场概览看板", "📈 价格影响洞察", "💰 捡漏房源榜",
    "🎯 预算匹配与小区行情", "🤖 智能估价与性价比",
])

# --- Tab 1: 市场概览看板 ---
with tab1:
    st.subheader("核心市场指标")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("当前筛选房源", f"{len(filtered_df)} 套")
    col2.metric("平均挂牌单价", f"{filtered_df['挂牌单价(元/㎡)'].mean():,.0f} 元/㎡")
    col3.metric("挂牌单价中位数", f"{filtered_df['挂牌单价(元/㎡)'].median():,.0f} 元/㎡")
    col4.metric("覆盖行政区", f"{filtered_df['行政区域'].nunique()} 个")

    st.caption("口径说明：本页统计基于在售挂牌快照，挂牌价是卖家要价，不等同于最终成交价。")

    st.markdown("---")
    st.subheader("各行政区挂牌单价对比")
    dist_stats = (
        filtered_df.groupby("行政区域")[["挂牌单价(元/㎡)"]]
        .mean().sort_values("挂牌单价(元/㎡)", ascending=False).reset_index()
    )
    fig1 = px.bar(
        dist_stats, x="行政区域", y="挂牌单价(元/㎡)",
        text=[f"{v:,.0f}" for v in dist_stats["挂牌单价(元/㎡)"]],
        color="挂牌单价(元/㎡)", color_continuous_scale="Blues",
    )
    fig1.update_traces(textposition="outside")
    fig1.update_layout(template="plotly_white", height=400, showlegend=False,
                       yaxis_title="元/㎡", yaxis_range=[0, dist_stats["挂牌单价(元/㎡)"].max() * 1.18])
    st.plotly_chart(fig1, width="stretch")

    fig_total = px.histogram(
        filtered_df, x="挂牌总价(万)", nbins=30,
        title="挂牌总价分布（看看主流价位在哪）",
        labels={"挂牌总价(万)": "挂牌总价(万元)"},
    )
    fig_total.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_total, width="stretch")

# --- Tab 2: 价格影响洞察 ---
with tab2:
    st.subheader("价格影响因素洞察")
    basis_word = "成交" if has_deal else "挂牌"
    st.write(f"用真实{basis_word}数据对比不同特征分组的均价，直观看出每个因素让房价差多少。")

    # 价格口径优先用成交单价；无成交价时降级为挂牌单价
    price_col = "成交单价(元/㎡)" if has_deal else "挂牌单价(元/㎡)"
    insight_df = filtered_df.dropna(subset=[price_col]).copy()
    insight_df[price_col] = pd.to_numeric(insight_df[price_col], errors="coerce")
    insight_df = insight_df[insight_df[price_col] > 0].copy()

    if insight_df.empty:
        st.info("当前筛选没有可用的价格数据，请调整左侧区域筛选。")
    else:
        # 派生分段字段，把连续变量变成可对比的分组
        insight_df["房龄段"] = pd.cut(
            insight_df["房龄(年)"], bins=[-1, 5, 10, 15, 20, 200],
            labels=["5年内", "6-10年", "11-15年", "16-20年", "20年以上"],
        )
        insight_df["面积段"] = pd.cut(
            insight_df["建筑面积(㎡)"], bins=[0, 70, 90, 120, 150, 10000],
            labels=["70㎡以下", "70-90㎡", "90-120㎡", "120-150㎡", "150㎡以上"],
        )

        factor = st.selectbox(
            "选择要分析的因素",
            ["行政区域", "装修", "楼层", "房龄段", "面积段"],
            help="切换因素，查看该因素不同分组下的平均成交单价",
        )

        group = (
            insight_df.dropna(subset=[factor])
            .groupby(factor)[price_col].agg(["mean", "count"]).reset_index()
        )
        group = group[group["count"] >= 10]
        # 装修与楼层按自然顺序展示，其他因素按均价从高到低
        if factor == "装修":
            order = ["毛坯", "简装", "精装"]
        elif factor == "楼层":
            order = ["低楼层", "中楼层", "高楼层"]
        else:
            order = None
        if order:
            group = group[group[factor].isin(order)]
            group[factor] = pd.Categorical(group[factor], categories=order, ordered=True)
            group = group.sort_values(factor)
        else:
            group = group.sort_values("mean", ascending=False)

        if group.empty:
            st.info(f"当前筛选下「{factor}」各分组样本不足（每组需≥10条），请放宽左侧区域筛选或换个因素。")
        else:
            overall = insight_df[price_col].mean()
            top = group.loc[group["mean"].idxmax()]
            bottom = group.loc[group["mean"].idxmin()]
            gap_pct = (top["mean"] - bottom["mean"]) / max(bottom["mean"], 1) * 100

            fig_factor = px.bar(
                group, x=factor, y="mean",
                text=[f"{v:,.0f}" for v in group["mean"]],
                title=f"不同{factor}的均价对比（整体均价 {overall:,.0f} 元/㎡）",
                labels={"mean": "平均单价(元/㎡)"},
                color="mean", color_continuous_scale="Blues",
            )
            fig_factor.update_traces(textposition="outside")
            fig_factor.update_layout(
                template="plotly_white", height=420, showlegend=False,
                yaxis_range=[0, group["mean"].max() * 1.18],
            )
            st.plotly_chart(fig_factor, width="stretch")

            st.info(
                f"📌 **解读**：{factor} 中，**{top[factor]}** 均价最高（{top['mean']:,.0f} 元/㎡），"
                f"**{bottom[factor]}** 最低（{bottom['mean']:,.0f} 元/㎡），"
                f"两者相差 **{gap_pct:.1f}%**。"
            )

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            age_trend = (
                insight_df.groupby("房龄(年)")[price_col]
                .agg(["mean", "count"]).reset_index()
            )
            age_trend = age_trend[
                (age_trend["房龄(年)"] <= 30) & (age_trend["count"] >= 20)
            ]
            if not age_trend.empty:
                fig_age = px.line(
                    age_trend, x="房龄(年)", y="mean", markers=True,
                    title="房龄与单价趋势（房龄越大，单价越低）",
                    labels={"mean": "平均单价(元/㎡)"},
                )
                fig_age.update_layout(template="plotly_white", height=340)
                st.plotly_chart(fig_age, width="stretch")
            else:
                st.info("房龄样本不足，无法绘制趋势图。")

        with col_b:
            sample_box = insight_df.sample(n=min(3000, len(insight_df)), random_state=42)
            fig_box = px.box(
                sample_box, x="行政区域", y=price_col,
                title="各行政区单价分布（抽样 3000 条）",
                labels={price_col: "单价(元/㎡)"},
            )
            fig_box.update_layout(template="plotly_white", height=340)
            st.plotly_chart(fig_box, width="stretch")

        with st.expander("🤖 查看随机森林模型的量化重要性排名"):
            st.write("上面的分组对比看「单价差多少」，这里给出模型量化后的「解释力权重」，两者互为印证。")
            importance_map = importance_from_pack(model_pack)
            if importance_map:
                imp_df = pd.DataFrame({
                    "特征": list(importance_map.keys()),
                    "重要性": list(importance_map.values()),
                }).sort_values("重要性", ascending=True)
                fig_imp = px.bar(
                    imp_df, x="重要性", y="特征", orientation="h",
                    text=[f"{v:.1%}" for v in imp_df["重要性"]],
                    title=f"特征对{'成交' if has_deal else '挂牌'}单价的贡献度（真实数据训练）",
                    labels={"重要性": "重要性权重"},
                    color="重要性", color_continuous_scale="Blues",
                )
                fig_imp.update_traces(textposition="outside")
                fig_imp.update_layout(template="plotly_white", height=320, showlegend=False)
                st.plotly_chart(fig_imp, width="stretch")
            else:
                st.write("模型不可用，无法计算量化重要性。")

# --- Tab 3: 捡漏房源榜 ---
with tab3:
    st.subheader("💰 捡漏房源榜")
    deals_df, deals_path = load_deals_sample()
    if deals_df is None:
        st.write(
            "挂牌快照无逐套成交价，这里改用**同区域、同面积段挂牌单价偏低**的逻辑找性价比房源："
            "把每套房源与所在区、同面积段的中位数单价对比，低于中位数越多越值得关注。"
            "偏离特别大的多为房龄较长或楼层不佳的老旧房源，请结合实际情况判断。"
        )
        bargain = filtered_df.dropna(subset=["挂牌单价(元/㎡)", "挂牌总价(万)"]).copy()
        bargain["挂牌单价(元/㎡)"] = pd.to_numeric(bargain["挂牌单价(元/㎡)"], errors="coerce")
        bargain["挂牌总价(万)"] = pd.to_numeric(bargain["挂牌总价(万)"], errors="coerce")
        bargain = bargain[(bargain["挂牌单价(元/㎡)"] > 0) & (bargain["挂牌总价(万)"] > 20)]
        bargain["面积段"] = pd.cut(
            bargain["建筑面积(㎡)"], bins=[0, 70, 90, 120, 150, 10000],
            labels=["70㎡以下", "70-90㎡", "90-120㎡", "120-150㎡", "150㎡以上"],
        )
        grp = bargain.groupby(["行政区域", "面积段"])["挂牌单价(元/㎡)"]
        bargain["组内中位数"] = grp.transform("median")
        bargain["组内样本数"] = grp.transform("count")
        bargain = bargain[bargain["组内样本数"] >= 5]
        if bargain.empty:
            st.info("同区域同面积段样本不足，无法计算捡漏榜。请放宽左侧区域筛选。")
        else:
            bargain["低于中位(%)"] = (
                (bargain["组内中位数"] - bargain["挂牌单价(元/㎡)"])
                / bargain["组内中位数"] * 100
            ).round(1)
            top_n = st.slider("显示前 N 套", 5, 30, 15, key="bargain_topn_list")
            show_cols = ["小区", "行政区域", "面积段", "建筑面积(㎡)", "楼层",
                         "挂牌单价(元/㎡)", "组内中位数", "低于中位(%)", "挂牌总价(万)"]
            show_cols = [c for c in show_cols if c in bargain.columns]
            top = bargain.sort_values("低于中位(%)", ascending=False).head(top_n)[show_cols]
            st.dataframe(top, width="stretch", hide_index=True)
            if len(top) > 0:
                best = top.iloc[0]
                st.success(
                    f"🏆 本期性价比之星：**{best['小区']}**（{best['行政区域']}·{best['面积段']}），"
                    f"挂牌单价 {best['挂牌单价(元/㎡)']:,.0f} 元/㎡，"
                    f"比同区域同面积段中位数低 **{best['低于中位(%)']:.1f}%**。"
                )
            dist_bargain = bargain.groupby("行政区域")["低于中位(%)"].mean().sort_values(ascending=False)
            if len(dist_bargain) > 0:
                fig_b = px.bar(
                    x=dist_bargain.index, y=dist_bargain.values,
                    title="各行政区平均低于同组中位数的幅度",
                    labels={"x": "行政区域", "y": "低于中位数(%)"},
                    color=dist_bargain.values, color_continuous_scale="Teal",
                )
                fig_b.update_layout(template="plotly_white", height=320, showlegend=False)
                st.plotly_chart(fig_b, width="stretch")
    else:
        st.write(
            "本榜基于**历史真实成交样本**（2017 年链家成都逐套成交记录），按议价空间排序："
            "议价空间 =（挂牌总价 − 成交总价）÷ 挂牌总价。"
            "它演示的是「挂牌与成交之间通常有空间」这一分析方法，不是实时房源推荐。"
        )
        st.caption(f"数据来源：{deals_path} · 共 {len(deals_df):,} 条历史成交样本（与当前挂牌快照分开）")
        common = set(selected_districts) & set(deals_df["行政区域"].dropna().unique())
        if common and len(selected_districts) < len(available):
            deals_view = deals_df[deals_df["行政区域"].isin(common)]
        else:
            deals_view = deals_df
        bargain = deals_view.dropna(subset=["成交总价(万)", "挂牌总价(万)"]).copy()
        bargain["挂牌总价(万)"] = pd.to_numeric(bargain["挂牌总价(万)"], errors="coerce")
        bargain["成交总价(万)"] = pd.to_numeric(bargain["成交总价(万)"], errors="coerce")
        bargain = bargain[
            (bargain["挂牌总价(万)"] > 0) & (bargain["成交总价(万)"] > 20)
        ]
        bargain["议价空间(%)"] = (
            (bargain["挂牌总价(万)"] - bargain["成交总价(万)"])
            / bargain["挂牌总价(万)"] * 100
        ).round(2)
        # 真实议价空间 99% 分位约 16%，保留 -20%~20% 区间，过滤明显异常的脏记录
        bargain = bargain[bargain["议价空间(%)"].between(-20, 20)]

        top_n = st.slider("显示前 N 套", 5, 50, 15, key="bargain_topn")
        show_cols = ["小区", "行政区域", "建筑面积(㎡)", "楼层", "装修",
                     "挂牌总价(万)", "成交总价(万)", "议价空间(%)"]
        show_cols = [c for c in show_cols if c in bargain.columns]
        top = bargain.sort_values("议价空间(%)", ascending=False).head(top_n)[show_cols]
        st.dataframe(top, width="stretch", hide_index=True)

        if len(top) > 0:
            best = top.iloc[0]
            st.success(
                f"🏆 本期捡漏冠军：**{best['小区']}**（{best['行政区域']}），"
                f"挂牌 {best['挂牌总价(万)']:.1f} 万，成交 {best['成交总价(万)']:.1f} 万，"
                f"议价空间高达 **{best['议价空间(%)']:.1f}%**。"
            )

        dist_bargain = bargain.groupby("行政区域")["议价空间(%)"].mean().sort_values(ascending=False)
        if len(dist_bargain) > 0:
            fig_b = px.bar(
                x=dist_bargain.index, y=dist_bargain.values,
                title="各行政区平均议价空间",
                labels={"x": "行政区域", "y": "平均议价空间(%)"},
                color=dist_bargain.values, color_continuous_scale="Teal",
            )
            fig_b.update_layout(template="plotly_white", height=320, showlegend=False)
            st.plotly_chart(fig_b, width="stretch")


# --- Tab 4: 预算匹配与小区行情 ---
with tab4:
    st.subheader("🎯 预算匹配与小区行情")
    sub_budget, sub_community = st.tabs(["💵 按预算找房", "🏘️ 小区行情卡"])

    with sub_budget:
        st.write("输入总预算，看看当前筛选范围内能买到哪些房源。")
        budget = st.number_input("预算上限（万元）", min_value=50, max_value=3000,
                                 value=300, step=50, key="budget_input")
        price_col = "成交总价(万)" if has_deal else "挂牌总价(万)"
        if price_col in filtered_df.columns:
            affordable = filtered_df.dropna(subset=[price_col]).copy()
            affordable = affordable[pd.to_numeric(affordable[price_col], errors="coerce") <= budget]
            c1, c2, c3 = st.columns(3)
            c1.metric("预算内房源", f"{len(affordable)} 套")
            c2.metric("预算内均价",
                      f"{affordable['挂牌单价(元/㎡)'].mean():,.0f} 元/㎡" if len(affordable) else "—")
            c3.metric("平均面积",
                      f"{affordable['建筑面积(㎡)'].mean():.0f} ㎡" if len(affordable) else "—")
            show_cols = ["小区", "行政区域", "建筑面积(㎡)", "楼层", "装修", price_col]
            show_cols = [c for c in show_cols if c in affordable.columns]
            st.dataframe(
                affordable.sort_values(price_col).head(50)[show_cols],
                width="stretch", hide_index=True,
            )
        else:
            st.info("当前数据缺少价格字段，无法进行预算匹配。")

    with sub_community:
        st.write("选择小区，查看其在售挂牌表现与价格分布。" if not has_deal
                 else "选择小区，查看其历史成交表现与价格分布。")
        communities = sorted(df["小区"].dropna().astype(str).unique())
        kw = st.text_input("输入小区名称关键词", key="community_kw")
        if kw:
            candidates = [c for c in communities if kw in c][:100]
        else:
            candidates = communities[:100]
        if not candidates:
            st.info("没有匹配到小区，请换个关键词。")
        else:
            target = st.selectbox("匹配到的小区", candidates, key="community_select")
            cdf = df[df["小区"].astype(str) == target]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("在售挂牌" if not has_deal else "历史成交", f"{len(cdf)} 套")
            m2.metric("平均成交单价",
                      f"{cdf['成交单价(元/㎡)'].mean():,.0f} 元/㎡"
                      if has_deal and cdf["成交单价(元/㎡)"].notna().any() else "—")
            m3.metric("平均挂牌单价", f"{cdf['挂牌单价(元/㎡)'].mean():,.0f} 元/㎡")
            if has_deal and cdf["折价率(%)"].notna().any():
                m4.metric("平均议价空间", f"{100 - cdf['折价率(%)'].mean():.2f}%")
            else:
                m4.metric("平均议价空间", "—")
            price_hist = "成交单价(元/㎡)" if has_deal else "挂牌单价(元/㎡)"
            if cdf[price_hist].notna().sum() > 1:
                fig_c = px.histogram(
                    cdf.dropna(subset=[price_hist]), x=price_hist,
                    nbins=30, title=f"{target} {'成交' if has_deal else '挂牌'}单价分布",
                )
                fig_c.update_layout(template="plotly_white", height=320)
                st.plotly_chart(fig_c, width="stretch")


# --- Tab 5: 智能估价与性价比 ---
with tab5:
    st.subheader("单套估价与性价比计算器")
    st.write("输入房源特征，模型给出参考价区间，并与同区域挂牌中位数对比。")

    with st.form("valuation_form"):
        col_x, col_y, col_z = st.columns(3)
        with col_x:
            in_district = st.selectbox("所在区域", DISTRICTS)
            in_area = st.number_input("建筑面积 (㎡)", min_value=30, max_value=300, value=90, step=10)
        with col_y:
            in_age = st.slider("房龄 (年)", 0, 30, 5)
            in_floor = st.selectbox("楼层", ["低楼层", "中楼层", "高楼层"])
        with col_z:
            in_deco = st.selectbox("装修状况", ["毛坯", "简装", "精装"])
            submit = st.form_submit_button("🚀 生成估价报告")

    if submit:
        real_median = filtered_df.loc[
            filtered_df["行政区域"] == in_district, "挂牌单价(元/㎡)"
        ].median()
        district_median = real_median if pd.notna(real_median) else district_base_price.get(in_district, 18000)

        if model_pack and SKLEARN_OK:
            est_unit_price = predict_price(model_pack, in_district, in_area, in_age, in_floor, in_deco)
            sample_word = "成交" if model_pack["target"] == "成交单价(元/㎡)" else "挂牌"
            method_note = (
                f"🤖 随机森林模型预测（{model_pack['n']:,} 条真实{sample_word}样本训练，"
                f"训练集平均绝对误差约 ±{model_pack['mae']:,.0f} 元/㎡）"
            )
        else:
            # 模型不可用时的降级方案，保证演示流程不断
            deco_factor = {"毛坯": 0.95, "简装": 1.0, "精装": 1.05}[in_deco]
            age_factor = max(0.7, 1 - in_age * 0.01)
            floor_factor = {"低楼层": 0.98, "中楼层": 1.02, "高楼层": 1.0}[in_floor]
            est_unit_price = district_median * deco_factor * age_factor * floor_factor
            method_note = "⚙️ 内置规则估算（模型不可用时的自动降级方案）"

        est_total = est_unit_price * in_area / 10000
        band_low = est_unit_price * 0.95
        band_high = est_unit_price * 1.05

        st.success(f"### 估价结果：本套房源参考总价约为 **{est_total:.1f} 万元**")
        st.info(
            f"**单价参考：** {est_unit_price:,.0f} 元/㎡"
            f"（合理区间 {band_low:,.0f} – {band_high:,.0f} 元/㎡）。\n\n"
            f"**估价方法：** {method_note}。\n\n"
            f"**区域基准：** {district_median:,.0f} 元/㎡"
            f"（{'同区域真实挂牌中位数' if pd.notna(real_median) else '内置基准价'}）。\n\n"
            f"**议价提示：** 建议挂牌价可设在 {est_total * 1.05:.1f} 万元左右，预留约 5%-8% 议价空间。"
        )

        st.markdown("#### 📊 性价比对比")
        if pd.notna(real_median):
            diff_pct = (est_unit_price - district_median) / district_median * 100
            if diff_pct < -5:
                st.write(f"✅ **高性价比**：该房源预估单价比该区域挂牌中位数低 **{-diff_pct:.1f}%**。如果实际挂牌价在这个区间，强烈建议关注。")
            elif diff_pct > 5:
                st.write(f"⚠️ **存在溢价**：该房源预估单价比该区域挂牌中位数高 **{diff_pct:.1f}%**。请仔细考量楼层或装修是否有特殊优势。")
            else:
                st.write("⚖️ **价格中规中矩**：该房源预估单价与该区域挂牌中位数基本持平。")
        else:
            st.write("当前区域无足够挂牌样本，无法进行性价比对比。")
