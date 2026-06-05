import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from hw4 import run_experiment

# 1. 設定 Streamlit 頁面
st.set_page_config(
    page_title="互動式線性回歸模擬器",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. 注入精美的 CSS 樣式 (Premium Aesthetics)
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .metric-container {
        background-color: #f1f3f6;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #2b5c8f;
        margin-bottom: 15px;
    }
    .metric-container-error {
        background-color: #fff5f5;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #e03e3e;
        margin-bottom: 15px;
    }
    .section-header {
        font-size: 1.2rem;
        font-weight: bold;
        color: #2b5c8f;
        margin-top: 10px;
        margin-bottom: 15px;
        border-bottom: 2px solid #2b5c8f;
        padding-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

# 3. 標題與說明
st.title("📈 可互動線性回歸模擬器 (Linear Regression Simulator)")
st.markdown("這個 Streamlit 網頁應用程式能讓您手動或隨機生成線性回歸模擬數據，即時顯示擬合結果、效能指標以及前 10 大離群值。")

# 4. 側邊欄參數設定
st.sidebar.header("🛠️ 參數與設置")

# 切換手動或隨機模式
random_mode = st.sidebar.checkbox("🎲 隨機生成真實參數 (HW4 預設規則)", value=False,
                                 help="勾選此選項後，參數 a、b 及 var 將使用隨機數種子在規範區間內隨機生成。")

seed = st.sidebar.number_input("隨機數種子 (seed)", min_value=0, max_value=999999, value=42, step=1)
n = st.sidebar.slider("樣本數 (n)", min_value=10, max_value=5000, value=1000, step=10)

# 決定 a, b, var 的真實值
if random_mode:
    # 若為隨機模式，重現 HW4.py 中的隨機參數生成邏輯，以便與 UI 連動顯示
    rng_check = np.random.default_rng(seed)
    a_real = rng_check.uniform(-50, 50)
    b_real = rng_check.uniform(0, 100)
    var_real = rng_check.uniform(0, 300)
    
    st.sidebar.info(f"**已隨機生成真實參數：**\n- a (斜率) = {a_real:.4f}\n- b (截距) = {b_real:.4f}\n- var (方差) = {var_real:.4f}")
    
    # 呼叫 HW4 中的 run_experiment，傳入 None 觸發隨機生成
    model, df, outlier_df, fig = run_experiment(n=n, seed=seed, a=None, b=None, var=None)
else:
    # 若為手動模式，使用 sliders 調整
    a_real = st.sidebar.slider("真實斜率 (a)", min_value=-50.0, max_value=50.0, value=27.4, step=0.1)
    b_real = st.sidebar.slider("真實截距 (b)", min_value=0.0, max_value=100.0, value=43.9, step=0.1)
    var_real = st.sidebar.slider("雜訊方差 (var)", min_value=0.0, max_value=300.0, value=257.6, step=1.0)
    
    # 呼叫 HW4 中的 run_experiment，傳入指定參數
    model, df, outlier_df, fig = run_experiment(n=n, seed=seed, a=a_real, b=b_real, var=var_real)

# 5. 提取估計值與計算指標
a_est = model.coef_[0]
b_est = model.intercept_
delta_a = abs(a_real - a_est)
delta_b = abs(b_real - b_est)

r2 = r2_score(df['y'], df['y_pred'])
mae = mean_absolute_error(df['y'], df['y_pred'])
mse = mean_squared_error(df['y'], df['y_pred'])
rmse = np.sqrt(mse)

# 6. 版面佈局：左右分欄
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown('<div class="section-header">📊 數據分佈與回歸線 (Matplotlib Visualization)</div>', unsafe_allow_html=True)
    # 顯示高品質圖表
    st.pyplot(fig, use_container_width=True)

with col2:
    st.markdown('<div class="section-header">🔍 參數比對與估計誤差</div>', unsafe_allow_html=True)
    
    # 斜率 error
    st.markdown(f"""
    <div class="metric-container">
        <div class="metric-title">真實斜率 (a) vs 估計斜率 (â)</div>
        <div class="metric-value">{a_real:.4f} → {a_est:.4f}</div>
        <div style="font-size:0.85rem; color:#d62728; font-weight:bold;">絕對誤差 Δa: {delta_a:.6f}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # 截距 error
    st.markdown(f"""
    <div class="metric-container">
        <div class="metric-title">真實截距 (b) vs 估計截距 (b̂)</div>
        <div class="metric-value">{b_real:.4f} → {b_est:.4f}</div>
        <div style="font-size:0.85rem; color:#d62728; font-weight:bold;">絕對誤差 Δb: {delta_b:.6f}</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-header">📝 擬合效能評估指標 (Regression Metrics)</div>', unsafe_allow_html=True)
    
    # 效能指標卡片
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.metric("決定係數 R² Score", f"{r2:.4f}")
        st.metric("平均絕對誤差 MAE", f"{mae:.2f}")
    with m_col2:
        st.metric("均方根誤差 RMSE", f"{rmse:.2f}")
        st.metric("均方誤差 MSE", f"{mse:.2f}")

# 7. 離群值表格展示
st.markdown('<div class="section-header">⚠️ 殘差絕對值前 10 大離群值 (Top 10 Outliers)</div>', unsafe_allow_html=True)
st.markdown("以下為殘差絕對值 $|y - ŷ|$ 最大的前 10 筆資料點（已自動在上方圖表以橘色標記並標註點號與殘差）：")

# 格式化顯示 DataFrame
styled_outlier_df = outlier_df.copy()
styled_outlier_df = styled_outlier_df.rename(columns={
    'x': '自變數 x',
    'y': '實際值 y',
    'y_pred': '預測值 y_pred',
    'residual': '殘差 residual',
    'abs_residual': '絕對殘差 |residual|'
})

st.dataframe(
    styled_outlier_df[['自變數 x', '實際值 y', '預測值 y_pred', '殘差 residual', '絕對殘差 |residual|']],
    use_container_width=True
)

# 8. 如何在本地與線上部署的說明
st.markdown("---")
st.markdown("""
### 🚀 如何運行與部署此 Streamlit App？

#### 1. 在本地模式下運行 (Local Execution)
您可以在終端機輸入以下指令啟動此應用程式：
```bash
streamlit run app.py
```
這將會在您的瀏覽器自動打開本地網址（通常為 `http://localhost:8501`）。

#### 2. 部署至 Streamlit Community Cloud (Streamlit.app)
若您想讓其他人也可以在線上使用這個模擬器，您可以遵循以下步驟：
1. 將 `HW4.py`、`app.py` 存放在 Git 儲存庫（例如 GitHub）中。
2. 在儲存庫根目錄下建立一個名為 `requirements.txt` 的檔案，內容如下：
   ```text
   numpy
   pandas
   scikit-learn
   matplotlib
   streamlit
   ```
3. 登入 [Streamlit Community Cloud](https://share.streamlit.io/) 並連結您的 GitHub 帳號。
4. 點選 **"New app"**，選擇您的 GitHub 儲存庫、分支（Branch）以及主入口檔案 `app.py`。
5. 點選 **"Deploy"**，只需幾分鐘即可完成雲端部署！
""")
