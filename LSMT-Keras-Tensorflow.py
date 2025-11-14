import gradio as gr
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from datetime import datetime, timedelta
import plotly.graph_objects as go
import warnings
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")

# ========================================
# 1. MODELO KERAS (LSTM o GRU)
# ========================================
def create_keras_model(model_type='LSTM', seq_len=30, dropout=0.2):
    model = Sequential()
    if model_type == 'LSTM':
        model.add(LSTM(100, input_shape=(seq_len, 1), return_sequences=False))
    elif model_type == 'GRU':
        model.add(GRU(100, input_shape=(seq_len, 1), return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model


# ========================================
# 2. PREPARAR DATOS
# ========================================
def prepare_data(days_back=90, seq_len=30):
    data = yf.download("USDVES=X", period=f"{days_back}d", progress=False)
    if data.empty or len(data) < seq_len:
        raise ValueError("No hay suficientes datos.")
    
    prices = data['Close'].values.reshape(-1, 1)
    dates = data.index[seq_len:]
    
    scaler = MinMaxScaler()
    scaled_prices = scaler.fit_transform(prices)
    
    X, y = [], []
    for i in range(seq_len, len(scaled_prices)):
        X.append(scaled_prices[i-seq_len:i])
        y.append(scaled_prices[i])
    X, y = np.array(X), np.array(y)
    
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    return X_train, y_train, X_test, y_test, scaler, scaled_prices, prices, dates


# ========================================
# 3. ENTRENAR MODELO
# ========================================
def train_keras_model(model, X_train, y_train, epochs=50):
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)
    return model


# ========================================
# 4. PREDICCIÓN FUTURA (Keras)
# ========================================
def predict_future_keras(model, last_seq, scaler, num_days, recent_trend, current_price):
    seq = last_seq.copy()
    preds = []
    for _ in range(num_days):
        x = seq[-30:].reshape(1, 30, 1)
        pred_scaled = model.predict(x, verbose=0)[0][0]
        pred = scaler.inverse_transform([[pred_scaled]])[0][0]
        preds.append(pred)
        seq = np.append(seq, [[pred_scaled]], axis=0)
    
    # Aplicar tendencia y cape
    final_preds = []
    for i, p in enumerate(preds):
        adjusted = p + (recent_trend * i)
        capped = min(adjusted, current_price + 5 * (i + 1))
        capped = max(capped, current_price * 0.98)
        final_preds.append(capped)
    
    return np.array(final_preds)


# ========================================
# 5. MÉTRICAS
# ========================================
def get_metrics(model_type, seq_len):
    try:
        X_train, y_train, X_test, y_test, scaler, _, _, _ = prepare_data(90, seq_len)
        model = create_keras_model(model_type, seq_len)
        model = train_keras_model(model, X_train, y_train, 50)
        pred_test = model.predict(X_test, verbose=0)
        pred_test = scaler.inverse_transform(pred_test)
        actual_test = scaler.inverse_transform(y_test)
        mse = mean_squared_error(actual_test, pred_test)
        mape = mean_absolute_percentage_error(actual_test, pred_test) * 100
        return mse, mape
    except:
        return 9999.0, 999.0


# ========================================
# 6. FORMATEAR
# ========================================
def format_number(v):
    return f"{v:,.2f}".replace(",", "temp").replace(".", ",").replace("temp", ".")


# ========================================
# 7. EXPORTAR PNG
# ========================================
def export_plot_to_png(fig, date_str):
    os.makedirs("exports", exist_ok=True)
    path = f"exports/prediccion_{date_str}.png"
    fig.write_image(path, width=1200, height=600, scale=2)
    return path


# ========================================
# 8. PREDICCIÓN PRINCIPAL
# ========================================
def predict_exchange(target_date_str, model_type, seq_len, amount=1.0):
    if amount < 0:
        return "Error: Cantidad negativa.", None, None
    
    today = datetime.now().date()
    try:
        target_date = datetime.strptime(target_date_str.strip(), '%Y-%m-%d').date()
    except:
        return "Error: Fecha inválida.", None, None
    
    if target_date <= today:
        return "Error: Fecha futura.", None, None
    
    try:
        X_train, y_train, X_test, y_test, scaler, scaled_prices, prices, dates = prepare_data(90, seq_len)
    except Exception as e:
        return f"Error: {e}", None, None
    
    current_price = prices[-1][0]
    source = "yfinance"
    
    model = create_keras_model(model_type, seq_len)
    model = train_keras_model(model, X_train, y_train, 50)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        pred_test = model.predict(X_test, verbose=0)
        pred_test = scaler.inverse_transform(pred_test)
        actual_test = scaler.inverse_transform(y_test)
        mse = mean_squared_error(actual_test, pred_test)
        mape = mean_absolute_percentage_error(actual_test, pred_test) * 100
    
    recent_trend = np.mean(np.diff(prices[-7:].flatten())) if len(prices) > 1 else 0
    last_seq = scaled_prices[-seq_len:]
    num_days = (target_date - today).days
    warning = "Advertencia: >7 días especulativa." if num_days > 7 else ""
    
    if mape > 10:
        future_preds = np.array([current_price + recent_trend * i for i in range(1, num_days + 1)])
        method = "Lineal"
    else:
        future_preds = predict_future_keras(model, scaled_prices, scaler, num_days, recent_trend, current_price)
        method = f"{model_type} + Tendencia"
    
    predicted = future_preds[-1]
    converted = amount * predicted
    
    message = (
        f"Predicción {target_date}: ~{format_number(predicted)} Bs/USD ({method})\n"
        f"{format_number(amount)} USD ≈ {format_number(converted)} Bs\n"
        f"Hoy ({source}): {format_number(current_price)} Bs | Tendencia: {format_number(recent_trend)} Bs/día\n"
        f"MSE: {mse:.2f} | MAPE: {mape:.2f}%. {warning}"
    )
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates[-len(actual_test):], y=actual_test.flatten(), mode='lines', name='Real', line=dict(color='lime')))
    fig.add_trace(go.Scatter(x=dates[-len(pred_test):], y=pred_test.flatten(), mode='lines', name='Pred. Histórica', line=dict(color='cyan')))
    future_dates = [today + timedelta(days=i+1) for i in range(num_days)]
    fig.add_trace(go.Scatter(x=future_dates, y=future_preds, mode='lines', name='Pred. Futura', line=dict(dash='dash', color='orange')))
    fig.add_hline(y=current_price, line_dash="dot", line_color="red", annotation_text="Hoy")
    fig.update_layout(title='Predicción USD/VES (Keras)', template='plotly_dark', hovermode='x unified')
    
    png = export_plot_to_png(fig, target_date.strftime("%Y-%m-%d"))
    
    return message, fig, png


# ========================================
# 9. COMPARAR MODELOS
# ========================================
def compare_models(seq_len):
    mse_l, mape_l = get_metrics('LSTM', seq_len)
    mse_g, mape_g = get_metrics('GRU', seq_len)
    better = 'LSTM' if mape_l < mape_g else 'GRU'
    return f"LSTM: MSE={mse_l:.2f}, MAPE={mape_l:.2f}% | GRU: MSE={mse_g:.2f}, MAPE={mape_g:.2f}% → Mejor: {better}"


# ========================================
# 10. GRADIO
# ========================================
with gr.Blocks(theme=gr.themes.Glass()) as demo:
    gr.Markdown("<h1 style='text-align: center; color: #00ffcc;'>Predicción Dólar (Keras)</h1>")
    
    with gr.Tab("Predicción"):
        with gr.Row():
            with gr.Column():
                date_in = gr.Textbox(label="Fecha (YYYY-MM-DD)", value="2025-11-20")
                model_in = gr.Radio(['LSTM', 'GRU'], label="Modelo", value='LSTM')
                seq_in = gr.Slider(10, 60, 30, step=10, label="Lookback")
                amt_in = gr.Number(1.0, label="USD", minimum=0)
                btn = gr.Button("Predecir", variant="primary")
                
                out_txt = gr.Textbox(label="Resultado")
                out_plot = gr.Plot(label="Gráfico")
                out_file = gr.File(label="PNG")
                
                btn.click(predict_exchange, [date_in, model_in, seq_in, amt_in], [out_txt, out_plot, out_file])
    
    with gr.Tab("Comparar"):
        seq_cmp = gr.Slider(10, 60, 30, step=10)
        btn_cmp = gr.Button("Comparar")
        out_cmp = gr.Textbox()
        btn_cmp.click(compare_models, seq_cmp, out_cmp)
    
    with gr.Tab("Info"):
        gr.Markdown("**Keras + TensorFlow** | Entrenamiento rápido | Modelo secuencial | Ideal para prototipos")

demo.launch(share=False)