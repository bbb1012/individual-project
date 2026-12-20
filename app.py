import os

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="成都二手房决策支持系统", layout="wide", page_icon="🏠")

# ================= 数据与配置 =================
# 兼容两种存放位置：data/listings.csv（本地）与仓库根目录 listings.csv（Streamlit Cloud）
DATA_CANDIDATES = ["data/listings.csv", "listings.csv"]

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
    st.sidebar.warning("当前使用模拟数据。可上传 CSV，或运行 `python crawler.py` 采集真实挂牌数据。")
if not has_deal:
    st.sidebar.info("当前数据无逐套成交价，议价空间等指标不可计算。")

# ================= 主页面 =================
st.title("🏠 成都二手房价格影响因素分析与购房决策支持系统")
source_note = data_source if is_real_data else "模拟数据（演示用）"
st.markdown(
    f"本系统当前基于 **{len(df):,} 条**成都二手房记录（{source_note}），"
    "通过特征价格思路与统计对比，提供市场洞察与单套性价比判断。"
)

tab1, tab2, tab3 = st.tabs(["📊 市场概览看板", "📈 价格影响洞察", "🤖 智能估价与性价比"])

# --- Tab 1: 市场概览看板 ---
with tab1:
    st.subheader("核心市场指标")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("当前筛选房源", f"{len(filtered_df)} 套")
    col2.metric("平均挂牌单价", f"{filtered_df['挂牌单价(元/㎡)'].mean():,.0f} 元/㎡")

    if has_deal:
        col3.metric("平均成交单价", f"{filtered_df['成交单价(元/㎡)'].mean():,.0f} 元/㎡")
        avg_discount = 100 - filtered_df["折价率(%)"].mean()
        col4.metric("平均议价空间", f"{avg_discount:.2f}%", delta="挂牌价高于成交价", delta_color="inverse")
    else:
        col3.metric("平均成交单价", "—", help="真实挂牌数据不含逐套成交价")
        col4.metric("平均议价空间", "—", help="成交即下架，无法取得同一套房源的挂牌与成交配对")

    st.markdown("---")
    st.subheader("各行政区挂牌与成交单价对比")
    dist_stats = filtered_df.groupby("行政区域")[["挂牌单价(元/㎡)"]].mean().reset_index()

    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        x=dist_stats["行政区域"], y=dist_stats["挂牌单价(元/㎡)"],
        name="挂牌单价", marker_color="#636EFA",
    ))
    if has_deal:
        deal_stats = filtered_df.groupby("行政区域")[["成交单价(元/㎡)"]].mean().reset_index()
        fig1.add_trace(go.Bar(
            x=deal_stats["行政区域"], y=deal_stats["成交单价(元/㎡)"],
            name="成交单价", marker_color="#EF553B",
        ))
    fig1.update_layout(barmode="group", template="plotly_white", height=400,
                       yaxis_title="元/㎡")
    st.plotly_chart(fig1, use_container_width=True)

# --- Tab 2: 价格影响洞察 ---
with tab2:
    st.subheader("特征价格模型 (HPM) 洞察")
    st.write("分析各因素对房价的隐含溢价。以下特征重要性为**教学示意值**，"
             "实际 SHAP 排序需使用含真实成交价的样本训练模型。")

    col_a, col_b = st.columns(2)
    with col_a:
        features = ["建筑面积", "行政区域", "房龄", "装修状况", "楼层"]
        importance = [0.45, 0.25, 0.15, 0.10, 0.05]
        fig2 = px.bar(
            x=importance, y=features, orientation="h",
            title="特征对价格的贡献度（示意）",
            labels={"x": "重要性权重", "y": "特征"},
            color=importance, color_continuous_scale="Blues",
        )
        fig2.update_layout(template="plotly_white", height=350, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        sample_df = filtered_df.sample(n=min(2000, len(filtered_df)), random_state=42)
        fig3 = px.scatter(
            sample_df, x="建筑面积(㎡)", y="挂牌单价(元/㎡)",
            color="行政区域", size="挂牌总价(万)", opacity=0.6,
            title="面积与单价分布（随机抽样 2000 条，气泡大小代表总价）",
        )
        fig3.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig3, use_container_width=True)

# --- Tab 3: 智能估价与性价比 ---
with tab3:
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
        # 基准价优先取同区域真实挂牌中位数，无数据时用兜底基准价
        real_median = filtered_df.loc[
            filtered_df["行政区域"] == in_district, "挂牌单价(元/㎡)"
        ].median()
        base_price = real_median if pd.notna(real_median) else district_base_price.get(in_district, 18000)

        deco_factor = {"毛坯": 0.95, "简装": 1.0, "精装": 1.05}[in_deco]
        age_factor = max(0.7, 1 - in_age * 0.01)
        floor_factor = {"低楼层": 0.98, "中楼层": 1.02, "高楼层": 1.0}[in_floor]

        est_unit_price = base_price * deco_factor * age_factor * floor_factor
        est_total = est_unit_price * in_area / 10000

        st.success(f"### 估价结果：本套房源参考总价约为 **{est_total:.1f} 万元**")
        st.info(
            f"**单价参考：** {est_unit_price:,.0f} 元/㎡。\n\n"
            f"**基准来源：** {'同区域真实挂牌中位数' if pd.notna(real_median) else '内置基准价'}，"
            f"{base_price:,.0f} 元/㎡。\n\n"
            f"**模型提示：** 建议挂牌价可设在 {est_total * 1.05:.1f} 万元左右，预留约 5%-8% 议价空间。"
        )

        st.markdown("#### 📊 性价比对比")
        district_median = real_median
        if pd.notna(district_median):
            diff_pct = (est_unit_price - district_median) / district_median * 100
            if diff_pct < -5:
                st.write(f"✅ **高性价比**：该房源预估单价比该区域挂牌中位数低 **{-diff_pct:.1f}%**。如果实际挂牌价在这个区间，强烈建议关注。")
            elif diff_pct > 5:
                st.write(f"⚠️ **存在溢价**：该房源预估单价比该区域挂牌中位数高 **{diff_pct:.1f}%**。请仔细考量楼层或装修是否有特殊优势。")
            else:
                st.write("⚖️ **价格中规中矩**：该房源预估单价与该区域挂牌中位数基本持平。")
        else:
            st.write("当前区域无足够挂牌样本，无法进行性价比对比。")
