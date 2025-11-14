import gradio as gr
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from datetime import datetime, timedelta
import plotly.graph_objects as go
import warnings
import os
import requests
from bs4 import BeautifulSoup
import urllib3

# ========================================
# DESACTIVAR ADVERTENCIAS SSL (PARA DESARROLLO)
# ========================================
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ========================================
# 1. SCRAPING BCV OFICIAL (CON verify=False)
# ========================================
def get_bcv_price():
    """
    Obtiene el precio oficial del BCV por scraping directo.
    Usa verify=False para evitar errores SSL en Windows.
    """
    try:
        url = "https://www.bcv.org.ve/seccionportal/tipo-de-cambio-oficial-del-bcv"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        # verify=False ignora errores de certificado SSL
        response = requests.get(url, headers=headers, timeout=10, verify=False)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'lxml')
        
        # Múltiples selectores para máxima robustez
        selectors = [
            'strong:contains("USD")',
            'span.field--name-field-tasa-oficial',
            'div.views-field-field-tasa-oficial',
            'td:contains("USD")'
        ]
        
        price_text = None
        for sel in selectors:
            try:
                elem = soup.select_one(sel)
                if elem:
                    price_text = elem.get_text(strip=True)
                    break
            except:
                continue
        
        if not price_text:
            
            # Fallback: buscar cualquier número con "Bs" o "USD"
            import re
            matches = re.findall(r'[\d,]+\.?\d*\s*Bs\.?', response.text)
            if matches:
                price_text = matches[0]
        
        if price_text:
            price_clean = price_text.replace(',', '').replace('Bs.', '').replace('Bs', '').replace('USD', '').strip()
            return float(price_clean)
        return None
    except Exception as e:
        print(f"Error scraping BCV: {e}")
        return None


# ========================================
# 2. MODELO LSTM / GRU
# ========================================
class RecurrentModel(nn.Module):
    def __init__(self, model_type='LSTM', input_size=1, hidden_size=100, num_layers=1, output_size=1, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        if model_type == 'LSTM':
            self.recurrent = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        elif model_type == 'GRU':
            self.recurrent = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        else:
            raise ValueError("model_type debe ser 'LSTM' o 'GRU'")
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x, hidden=None):
        if hidden is None:
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            if isinstance(self.recurrent, nn.LSTM):
                c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
                hidden = (h0, c0)
            else:
                hidden = h0
        out, hidden = self.recurrent(x, hidden)
        out = self.dropout(out)
        return self.fc(out[:, -1, :]), hidden


# ========================================
# 3. PREPARAR DATOS (yfinance para histórico)
# ========================================
def prepare_data(days_back=90, seq_len=30):
    ticker = "USDVES=X"
    data = yf.download(ticker, period=f"{days_back}d", progress=False)
    if data.empty or len(data) < seq_len:
        raise ValueError("No hay suficientes datos históricos.")
    
    prices = data['Close'].values.reshape(-1, 1)
    dates = data.index[seq_len:]
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices)
    
    X, y = [], []
    for i in range(seq_len, len(scaled_prices)):
        X.append(scaled_prices[i-seq_len:i, 0])
        y.append(scaled_prices[i, 0])
    X = np.array(X)
    y = np.array(y)
    
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
    y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1)
    
    return X_train, y_train, X_test, y_test, scaler, scaled_prices, prices, dates


# ========================================
# 4. ENTRENAR MODELO
# ========================================
def train_model(model, X_train, y_train, epochs=100, lr=0.001):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        output, _ = model(X_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()
    return model


# ========================================
# 5. PREDICCIÓN FUTURA DIRECTA
# ========================================
def predict_future_direct(model, last_seq, scaler, num_days, recent_trend, current_price):
    current_seq = torch.tensor(last_seq.reshape(1, -1, 1), dtype=torch.float32)
    with torch.no_grad():
        pred_scaled, _ = model(current_seq)
    pred = scaler.inverse_transform(pred_scaled.numpy())[0][0]
    
    lstm_pred = pred + (recent_trend * (num_days - 1))
    max_reasonable = current_price + (5 * num_days)
    min_reasonable = current_price * 0.98
    
    final_pred = lstm_pred if min_reasonable <= lstm_pred <= max_reasonable else current_price + (recent_trend * num_days)
    future_prices = np.linspace(current_price, final_pred, num_days + 1)[1:]
    return future_prices.flatten()

# ========================================
# 6. MÉTRICAS
# ========================================
def get_metrics(model_type, seq_len):
    try:
        X_train, y_train, X_test, y_test, scaler, _, _, _ = prepare_data(days_back=90, seq_len=seq_len)
        model = RecurrentModel(model_type=model_type, hidden_size=100, dropout=0.2)
        model = train_model(model, X_train, y_train, epochs=100)
        
        with torch.no_grad():
            pred_test, _ = model(X_test)
            pred_test = scaler.inverse_transform(pred_test.numpy())
            actual_test = scaler.inverse_transform(y_test.numpy())
            mse = mean_squared_error(actual_test, pred_test)
            mape = mean_absolute_percentage_error(actual_test, pred_test) * 100
        return mse, mape
    except:
        return 9999.0, 999.0


# ========================================
# 7. FORMATEAR NÚMEROS
# ========================================
def format_number(value):
    value = float(value)
    formatted = f"{value:,.2f}"
    return formatted.replace(",", "temp").replace(".", ",").replace("temp", ".")


# ========================================
# 8. EXPORTAR PNG
# ========================================
def export_plot_to_png(fig, target_date):
    if not os.path.exists("exports"):
        os.makedirs("exports")
    filename = f"exports/prediccion_{target_date}.png"
    fig.write_image(filename, width=1200, height=600, scale=2)
    return filename


# ========================================
# 9. PREDICCIÓN PRINCIPAL
# ========================================
def predict_exchange(target_date_str, model_type, seq_len, amount=1.0):
    if amount < 0:
        return "Error: Cantidad negativa.", None, None
    
    today = datetime.now().date()
    try:
        target_date = datetime.strptime(target_date_str.strip(), '%Y-%m-%d').date()
    except ValueError:
        return "Error: Fecha inválida (YYYY-MM-DD).", None, None
    
    if target_date <= today:
        return "Error: Fecha debe ser futura.", None, None
    
    # === DATOS HISTÓRICOS ===
    try:
        X_train, y_train, X_test, y_test, scaler, scaled_prices, prices, dates = prepare_data(days_back=90, seq_len=seq_len)
    except Exception as e:
        return f"Error datos: {e}", None, None
    
    # === PRECIO BCV HOY (SCRAPING) ===
    bcv_price = get_bcv_price()
    if bcv_price is not None:
        current_price = bcv_price
        bcv_source = "BCV oficial (scraping)"
    else:
        current_price = prices[-1][0]
        bcv_source = "yfinance (fallback)"
    
    # === ENTRENAR ===
    model = RecurrentModel(model_type=model_type, input_size=1, hidden_size=100, num_layers=1, dropout=0.2)
    model = train_model(model, X_train, y_train, epochs=100)
    
    # === MÉTRICAS ===
    with torch.no_grad():
        pred_test, _ = model(X_test)
        pred_test = scaler.inverse_transform(pred_test.numpy())
        actual_test = scaler.inverse_transform(y_test.numpy())
        mse = mean_squared_error(actual_test, pred_test)
        mape = mean_absolute_percentage_error(actual_test, pred_test) * 100
    
    # === TENDENCIA ===
    recent_prices = prices[-7:].flatten()
    recent_trend = np.mean(np.diff(recent_prices)) if len(recent_prices) > 1 else 0
    
    last_seq = scaled_prices[-seq_len:].flatten()
    num_days = (target_date - today).days
    warning = "Advertencia: >7 días = especulativa." if num_days > 7 else ""
    
    # === PREDICCIÓN ===
    if mape > 10:
        future_preds = np.full(num_days, current_price + (recent_trend * num_days))
        pred_method = "Lineal (alta varianza)"
    else:
        future_preds = predict_future_direct(model, last_seq, scaler, num_days, recent_trend, current_price)
        pred_method = "LSTM + Tendencia"
    
    predicted_value = future_preds[-1]
    converted = amount * predicted_value
    
    # === MENSAJE ===
    pred_f = format_number(predicted_value)
    conv_f = format_number(converted)
    amt_f = format_number(amount)
    curr_f = format_number(current_price)
    
    message = (
        f"Predicción {target_date}: ~{pred_f} Bs por 1 USD ({pred_method})\n"
        f"{amt_f} USD ≈ {conv_f} Bs\n"
        f"Hoy ({bcv_source}): {curr_f} Bs | Tendencia: {format_number(recent_trend)} Bs/día\n"
        f"MSE: {mse:.2f} | MAPE: {mape:.2f}%. {warning}"
    )
    
    # === GRÁFICO ===
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates[-len(actual_test):], y=actual_test.flatten(),
                             mode='lines', name='Real (Test)', line=dict(color='lime')))
    fig.add_trace(go.Scatter(x=dates[-len(pred_test):], y=pred_test.flatten(),
                             mode='lines', name='Pred. Histórica', line=dict(color='cyan')))
    future_dates = [today + timedelta(days=i+1) for i in range(num_days)]
    fig.add_trace(go.Scatter(x=future_dates, y=future_preds,
                             mode='lines', name='Pred. Futura', line=dict(dash='dash', color='orange')))
    fig.add_hline(y=current_price, line_dash="dot", line_color="red", annotation_text="BCV Hoy")
    fig.update_layout(
        title='Predicción USD/VES (BCV Oficial)',
        xaxis_title='Fecha', yaxis_title='Bolívares por 1 USD',
        template='plotly_dark', hovermode='x unified'
    )
    
    png_path = export_plot_to_png(fig, target_date.strftime("%Y-%m-%d"))
    
    return message, fig, png_path


# ========================================
# 10. COMPARAR MODELOS
# ========================================
def compare_models(seq_len):
    mse_lstm, mape_lstm = get_metrics('LSTM', seq_len)
    mse_gru, mape_gru = get_metrics('GRU', seq_len)
    better = 'LSTM' if mape_lstm < mape_gru else 'GRU'
    return f"LSTM: MSE={mse_lstm:.2f}, MAPE={mape_lstm:.2f}% | GRU: MSE={mse_gru:.2f}, MAPE={mape_gru:.2f}% → Mejor: {better}"


# ========================================
# 11. INTERFAZ GRADIO
# ========================================
with gr.Blocks(theme=gr.themes.Glass(), title="Predicción BCV") as demo:
    gr.Markdown("<h1 style='text-align: center; color: #00ffcc;'>Predicción Dólar BCV (Oficial)</h1>")
    
    with gr.Tab("Predicción"):
        with gr.Row():
            with gr.Column():
                target_date = gr.Textbox(label="Fecha (YYYY-MM-DD)", placeholder="2025-11-15", value="2025-11-15")
                model_type = gr.Radio(['LSTM', 'GRU'], label="Modelo", value='LSTM')
                seq_len = gr.Slider(10, 60, 30, step=10, label="Días Lookback")
                amount = gr.Number(1.0, label="Cantidad USD", minimum=0)
                btn = gr.Button("Predecir", variant="primary")
                
                out_text = gr.Textbox(label="Resultado")
                out_plot = gr.Plot(label="Gráfico")
                out_file = gr.File(label="Descargar PNG")
                
                btn.click(
                    predict_exchange,
                    inputs=[target_date, model_type, seq_len, amount],
                    outputs=[out_text, out_plot, out_file]
                )
    
    with gr.Tab("Comparar Modelos"):
        with gr.Row():
            with gr.Column():
                comp_seq = gr.Slider(10, 60, 30, step=10, label="Lookback")
                comp_btn = gr.Button("Comparar")
                comp_out = gr.Textbox()
                comp_btn.click(compare_models, comp_seq, comp_out)
    
    with gr.Tab("Info"):
        gr.Markdown("""
        ### Características:
        - **BCV oficial**: Scraping directo (verify=False para SSL).
        - **Histórico**: yfinance.
        - **Fallback robusto**.
        - **Predicción estable**: LSTM + tendencia + cape.
        - **Export PNG** en `exports/`.
        - **Sin errores SSL**.
        """)

# ========================================
# 12. LANZAR
# ========================================
demo.launch(share=False)