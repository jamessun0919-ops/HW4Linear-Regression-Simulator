import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_experiment(n=1000, seed=42, a=None, b=None, var=None):
    """
    建立並執行一個可重複實驗的線性回歸模擬器。
    
    參數:
    - n: 樣本數 (預設為 1000)
    - seed: 隨機數種子 (預設為 42)
    - a: 真實斜率。若為 None，自 [-50, 50] 隨機抽樣。
    - b: 真實截距。若為 None，自 [0, 100] 隨機抽樣。
    - var: 真實雜訊方差 (variance)。若為 None，自 [0, 300] 隨機抽樣。
    
    回傳:
    - model: 已訓練的 sklearn.linear_model.LinearRegression 模型物件。
    - df: 包含原始數據與預測結果的 pandas DataFrame。
    - outlier_df: 殘差絕對值前 10 大的離群值 DataFrame。
    - fig: matplotlib Figure 物件。
    """
    # 1. 初始化隨機數產生器
    rng = np.random.default_rng(seed)
    
    # 2. 隨機產生真實參數 (若使用者未指定)
    if a is None:
        a = rng.uniform(-50, 50)
    if b is None:
        b = rng.uniform(0, 100)
    if var is None:
        var = rng.uniform(0, 300)
        
    # 3. 隨機產生自變數 x (均勻分布在 [-10, 10]) 與正態分布噪聲 N(0, var)
    x = rng.uniform(-10, 10, size=n)
    
    # 噪聲標準差為方差的平方根
    std_dev = np.sqrt(var)
    noise = rng.normal(loc=0.0, scale=std_dev, size=n) if var > 0 else np.zeros(n)
    
    # 計算真實因變數 y
    y = a * x + b + noise
    
    # 4. 建立 DataFrame 並進行線性回歸擬合
    df = pd.DataFrame({'x': x, 'y': y})
    
    X_train = df[['x']]
    y_train = df['y']
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 5. 進行預測並計算殘差
    df['y_pred'] = model.predict(X_train)
    df['residual'] = df['y'] - df['y_pred']
    df['abs_residual'] = df['residual'].abs()
    
    # 6. 提取估計參數
    a_est = model.coef_[0]
    b_est = model.intercept_
    
    # 計算各項評估指標
    r2 = r2_score(y_train, df['y_pred'])
    mae = mean_absolute_error(y_train, df['y_pred'])
    mse = mean_squared_error(y_train, df['y_pred'])
    rmse = np.sqrt(mse)
    
    # 計算真實參數與估計參數誤差
    delta_a = abs(a - a_est)
    delta_b = abs(b - b_est)
    
    # 7. 篩選殘差絕對值前十大的離群值 (Top 10 Outliers)
    outlier_df = df.sort_values(by='abs_residual', ascending=False).head(10)
    
    # 8. 繪製高品質圖表
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
    
    # 數據點（藍色）
    ax.scatter(df['x'], df['y'], color='#2b5c8f', alpha=0.4, edgecolors='none', s=20, label='Data Points (Blue)')
    
    # 為了畫出完美的 regression line，我們用 x 的極值做預測，並使用與訓練時相同的特徵名稱以避免 warnings
    x_line = pd.DataFrame({'x': [df['x'].min(), df['x'].max()]})
    y_line = model.predict(x_line)
    ax.plot(x_line['x'], y_line, color='#e03e3e', linewidth=2.5, label=f'Regression Line (Red): y = {a_est:.4f}x + {b_est:.4f}')
    
    # 離群值點（橘色標記並加黑框）
    ax.scatter(outlier_df['x'], outlier_df['y'], color='#ff9900', marker='o', s=80, 
               edgecolors='black', linewidths=1.2, zorder=5, label='Top 10 Outliers (Orange)')
    
    # 為離群點加上標記 label (顯示 index 與殘差)
    for idx, row in outlier_df.iterrows():
        ax.annotate(f"#{idx}\nRes: {row['residual']:.2f}", 
                    (row['x'], row['y']),
                    textcoords="offset points", 
                    xytext=(0, 10), 
                    ha='center', 
                    fontsize=8, 
                    fontweight='bold',
                    color='#d35400',
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec="#ff9900"))
        
    # 圖表美化
    ax.set_title('Linear Regression Simulator (Real vs. Estimated Model)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Independent Variable (x)', fontsize=11, labelpad=8)
    ax.set_ylabel('Dependent Variable (y)', fontsize=11, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    # 資訊框 (以 monospace 字體顯示所有統計與參數比對)
    stats_box_content = (
        f"=== Model Info ===\n"
        f"Sample Size (n): {n}\n"
        f"Random Seed    : {seed}\n\n"
        f"=== Parameters ===\n"
        f"Real a         : {a:.4f}\n"
        f"Est. a_hat     : {a_est:.4f}\n"
        f"Error da       : {delta_a:.6f}\n\n"
        f"Real b         : {b:.4f}\n"
        f"Est. b_hat     : {b_est:.4f}\n"
        f"Error db       : {delta_b:.6f}\n\n"
        f"Real Var (s2)  : {var:.4f}\n"
        f"Real Std Dev(s): {std_dev:.4f}\n\n"
        f"=== Evaluation ===\n"
        f"R^2 Score      : {r2:.4f}\n"
        f"MAE            : {mae:.4f}\n"
        f"MSE            : {mse:.4f}\n"
        f"RMSE           : {rmse:.4f}"
    )
    
    # 放置資訊文字框於適當位置
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#cccccc')
    ax.text(0.02, 0.98, stats_box_content, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='top', bbox=props, family='monospace')
    
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#cccccc')
    plt.tight_layout()
    
    # 印出結果至主機板
    print("="*60)
    print("               Linear Regression Simulator Results")
    print("="*60)
    print(f"Sample Size (n)     : {n}")
    print(f"Random Seed (seed)  : {seed}")
    print("-"*60)
    print(f"True Slope (a)      : {a:12.4f}  |  True Intercept (b)   : {b:12.4f}")
    print(f"Est. Slope (a_hat)  : {a_est:12.4f}  |  Est. Intercept (b_hat): {b_est:12.4f}")
    print(f"Slope Error (da)    : {delta_a:12.6f}  |  Intercept Error (db) : {delta_b:12.6f}")
    print(f"True Variance (var) : {var:12.4f}")
    print("-"*60)
    print(f"R-squared (R^2)     : {r2:.6f}")
    print(f"MAE                 : {mae:.6f}")
    print(f"MSE                 : {mse:.6f}")
    print(f"RMSE                : {rmse:.6f}")
    print("="*60)
    print("Top 10 Outliers:")
    print(outlier_df[['x', 'y', 'y_pred', 'residual', 'abs_residual']].to_string())
    print("="*60)
    
    return model, df, outlier_df, fig

if __name__ == '__main__':
    # 執行預設實驗 (n=1000, seed=42)
    model, df, outlier_df, fig = run_experiment(n=1000)
    
    # 將圖表存檔以供查看
    plot_path = 'linear_regression_simulation.png'
    fig.savefig(plot_path, dpi=150)
    print(f"Chart saved successfully to {plot_path}")
